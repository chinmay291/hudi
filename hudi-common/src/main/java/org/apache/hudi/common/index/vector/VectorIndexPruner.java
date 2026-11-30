/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

package org.apache.hudi.common.index.vector;

import java.io.Serializable;

/**
 * Selects the closest IVF centroids for a vector query.
 *
 * <p>Partition-aware posting filtering is deliberately outside this class. It ranks clusters only;
 * the query engine decides which postings are eligible for its table snapshot and predicates.
 */
public final class VectorIndexPruner implements Serializable {

  private static final long serialVersionUID = 1L;

  private final float[][] centroids;
  private final VectorDistanceMetric metric;

  public VectorIndexPruner(float[][] centroids, VectorDistanceMetric metric) {
    this.centroids = centroids;
    this.metric = metric;
  }

  /**
   * Below this many centroids the distances are computed inline: the pool's hand-off costs more than it saves.
   */
  static final int MIN_CENTROIDS_FOR_PARALLEL = 4096;

  /**
   * Returns up to {@code numProbes} cluster ids ordered by ascending distance, ties broken by the lower cluster
   * id.
   *
   * <p>Every centroid's distance is computed with {@link VectorDistanceMetric#compute}, exactly as a serial loop
   * would, but across the driver's cores ({@link VectorDriverParallelism}); the distance chain of a 1024-dimension
   * vector is latency-bound, so one core does little else. The {@code numProbes} smallest are then kept in a
   * bounded heap instead of sorting every centroid. The result is the same array a full sort by
   * (distance, cluster id) gives.
   */
  public int[] findTopClusters(float[] query, int numProbes) {
    if (numProbes <= 0) {
      throw new IllegalArgumentException("Number of probes must be greater than zero: " + numProbes);
    }
    if (centroids == null || centroids.length == 0) {
      return new int[0];
    }

    float[] distances = new float[centroids.length];
    VectorDriverParallelism.forEachIndex(centroids.length, MIN_CENTROIDS_FOR_PARALLEL,
        clusterId -> distances[clusterId] = metric.compute(query, centroids[clusterId]));
    return smallest(distances, Math.min(numProbes, centroids.length));
  }

  /**
   * The ids of the {@code k} smallest distances, ascending by (distance per {@link Float#compare}, id): a max-heap
   * of the best {@code k} seen so far, whose root is the worst of them.
   */
  static int[] smallest(float[] distances, int k) {
    int[] heap = new int[k];
    int size = 0;
    for (int id = 0; id < distances.length; id++) {
      if (size < k) {
        heap[size] = id;
        siftUp(heap, size, distances);
        size++;
      } else if (before(id, heap[0], distances)) {
        heap[0] = id;
        siftDown(heap, size, distances);
      }
    }
    // Drain the max-heap from the back: the root is always the worst remaining.
    int[] result = new int[size];
    for (int i = size - 1; i >= 0; i--) {
      result[i] = heap[0];
      heap[0] = heap[i];
      siftDown(heap, i, distances);
    }
    return result;
  }

  /** Whether {@code a} ranks before {@code b}: smaller distance, then smaller id. */
  private static boolean before(int a, int b, float[] distances) {
    int byDistance = Float.compare(distances[a], distances[b]);
    return byDistance != 0 ? byDistance < 0 : a < b;
  }

  private static void siftUp(int[] heap, int index, float[] distances) {
    int child = index;
    while (child > 0) {
      int parent = (child - 1) >>> 1;
      if (!before(heap[parent], heap[child], distances)) {
        return;
      }
      swap(heap, parent, child);
      child = parent;
    }
  }

  private static void siftDown(int[] heap, int size, float[] distances) {
    int parent = 0;
    while (true) {
      int worst = parent;
      int left = 2 * parent + 1;
      int right = left + 1;
      if (left < size && before(heap[worst], heap[left], distances)) {
        worst = left;
      }
      if (right < size && before(heap[worst], heap[right], distances)) {
        worst = right;
      }
      if (worst == parent) {
        return;
      }
      swap(heap, parent, worst);
      parent = worst;
    }
  }

  private static void swap(int[] heap, int i, int j) {
    int tmp = heap[i];
    heap[i] = heap[j];
    heap[j] = tmp;
  }

  public int numClusters() {
    return centroids == null ? 0 : centroids.length;
  }
}
