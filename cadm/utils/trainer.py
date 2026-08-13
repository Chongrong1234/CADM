class Trainer:
    def __init__(self, method, **kwargs):
        self.method = method
        self.kwargs = kwargs

    def train(self):
        return self.method.run()
