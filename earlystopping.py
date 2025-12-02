class EarlyStopper:
    def __init__(self, patience=5, min_delta=0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0              
        self.best_validation_loss = float('inf')
        self.early_stop = False

    def check_stop(self, validation_loss):
        if validation_loss < self.best_validation_loss - self.min_delta:
            self.best_validation_loss = validation_loss
            self.counter = 0 
            # 일반적으로 여기서 최적의 모델 가중치(state_dict)를 저장합니다.
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
            
        return self.early_stop