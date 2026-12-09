import numpy as np

class delauney:
    def __init__(self):
        pass
    def __call__(self, points, atcoords, atnums, indices):
        return self.computeWeights(points, atcoords, atnums, indices)
    @staticmethod
    def eta(r,r_A,r_B):
        # calculate eliptical coordinates
        # |r_A - r| - |r_B - r| for point r with pair(A, B) nucleus
        rA_dist = np.linalg.norm(r_A - r, axis=-1)
        rB_dist = np.linalg.norm(r_B - r, axis=-1)
        atomic_dist = np.linalg.norm(r_A - r_B)
        return (rA_dist - rB_dist) / atomic_dist
    def Del(atcoords):
        pass
    @staticmethod
    def kap(atcoords, points):
        # finds closest nucleus to each integration point
        n_p = np.linalg.norm(atcoords[:, None] - points, axis=-1)
        return np.argmin(n_p, axis=0)
    def computeWeights(self, points, atcoords, atnums, indices):
        """
        - points is an nparray (N,3) that contains all molecular grid points
        - atcoords provides the position of the nuclei as an nparray (N,3)
        example: atcoords = [
        [x0,y0,z0],
        [x1,y1,z1],...]
        - indices indicates which grid points belong to which atom. 
        For example, if indices = [0,100,220,300], then 
            atom 0: points[0:100]
            atom 1: points[100:200]
            atome 2: points[200:300]
        -Function will return the array W in shape of (N,)
            ex: W = [w0,w1,w2] - provides the weight for each grid point
        """
        D = self.Del(atcoords) #replace parameters with whatever is necessary
        W = np.zeroes(len(points))
        for i in atcoords:
            for j in points:
                ##line 16
                r = 0
                k = self.kap(r)
                """if i is either nearest neighbor or delauney neighbor
                    for l in k and it's neighbors
                        initialize C =1
                        for neighbors of l
                            x = eta()
                            S = ssf of x
                            C = C*S
                W = C/Sum of C?"""
