import numpy as np

class delauney:
    def __init__(self):
        pass
    def eta(r,Ri,Rj):
        pass
    def Del(atcoords):
        pass
    @staticmethod
    def kap(r, k, atcoords, D):
        """
        Walking Algorithm:
        - returns index of closest nucleus to r
        - r is an nparray (3,) that contains coordinates of the grid point
        - k is starting guess for closest nucleus
        - atcoords provides the position of the nuclei as an nparray (N,3)
        - D is the list of Delauney neighbors for each nucleus

        """
        #distance from r to k
        d_k = np.linalg.norm(r - atcoords[k])
        while True:
            #find the Delauney neighbor of k that is closest to r
            nghbrs = D[k]
            #for single atoms
            if len(nghbrs) == 0:
                return k
            d = np.linalg.norm(atcoords[nghbrs] - r, axis =-1)
            j = np.argmin(d)
            #if the neighbor is closer switch to it and continue loop
            if d[j] < d_k:
                k, d_k = nghbrs[j], d[j]
            #no closer neighbor return k
            else:
                return k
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
