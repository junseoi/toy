import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, accuracy_score
from sklearn.base import clone

class StandardClassifier:
    def __init__(self, X_train, X_test, y_train, y_test, config, model_type):
        self.config = config
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.model_type = model_type

        if self.model_type == "SGD":
            self.classifier = SGDClassifier(
                penalty=config['penalty'], 
                max_iter=config['max_iter'], 
                loss=config['loss'], 
                alpha=config['alpha'], 
                learning_rate=config['learning_rate'],
                verbose=1,
                random_state=42,
                n_jobs=config['n_jobs']
            )
        if self.model_type == "KNN":
            self.classifier = KNeighborsClassifier(
                n_neighbors=config['n_neighbors'],
                weights=config['weights'],
                algorithm=config['algorithm'],
                leaf_size=config['leaf_size'],
                p=config['p'],
                metric=config['metric'],
                n_jobs=config['n_jobs']
            )

    def cross_val_train(self):
        
        skfolds = StratifiedKFold(n_splits=self.config['kfolds'], shuffle=True, random_state=42,)
        dev_accuracies = []

        for train_index, dev_index in (skfolds.split(self.X_train, self.y_train)):
            X_train_fold, X_dev_fold = self.X_train[train_index], self.X_train[dev_index]
            y_train_fold, y_dev_fold = self.y_train[train_index], self.y_train[dev_index]

            model = clone(self.classifier)
            model.fit(X_train_fold, y_train_fold)

            y_pred = model.predict(X_dev_fold)
            acc = accuracy_score(y_dev_fold, y_pred)
            dev_accuracies.append(acc)

        print("-------------------------CROSS_VAL_TRAIN_RESULT-------------------------\n", end='')
        print(f"K-Fold Validation Mean accuracy: {np.mean(dev_accuracies)}")
        print(f"K-Fold Validation Standard deviation: {np.std(dev_accuracies)}")
        print("------------------------------------------------------------------------\n\n\n", end='')
    
    def train(self):
        self.classifier.fit(self.X_train, self.y_train)

    def test(self):
        y_test_pred = self.classifier.predict(self.X_test)

        print("-------------------------TEST_START-------------------------\n", end='')
        print(f'Test Accuracy for {self.model_type} Classifier is {accuracy_score(self.y_test, y_test_pred):.4f}')
        print(f'Test F1 score for {self.model_type} Classifier is {f1_score(self.y_test, y_test_pred, average="macro"):.4f}')  # 'average' 파라미터는 다중 클래스 문제에 적합한 평균 방식을 설정
        print("-------------------------TEST_END---------------------------\n\n\n", end='')

    def run(self):
        self.cross_val_train()
        self.train()
        self.test()