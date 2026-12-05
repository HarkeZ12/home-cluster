/* Barnes-Hut octree for galaxies.c (see tree.c). */
#ifndef TREE_H
#define TREE_H

/* Build the tree over all N particles. Also leaves the particles' Morton
 * order in tree_order() (a permutation of 0..N-1), which keeps particles
 * that are close in space close in memory. */
void tree_build(int N, const float *x, const float *y, const float *z, const float *m);

/* Accelerations on particles [first, first+n), walking the tree in groups of
 * consecutive particles. Opening angle theta: smaller is more accurate and
 * slower. phi (potential) and cost (seconds spent per particle) may be NULL.
 * Returns the number of particle-particle and particle-node interactions. */
double tree_forces(int first, int n, const float *x, const float *y, const float *z, const float *m, float theta,
                   float eps2, float *ax, float *ay, float *az, float *phi, float *cost);

const int *tree_order(void);
int tree_nodes(void);

#endif
