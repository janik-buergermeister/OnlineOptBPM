class OnlineInstance:
    def __init__(self, T, c_list, A_list, b, mean_T):
        self.T = T
        self.c = c_list
        self.A = A_list
        self.b = b
        self.mean_T = mean_T