import sys
import os
import gzip
import numpy as np
import matplotlib.pyplot as plt
from collections import OrderedDict

# 현재 파일(train.py)이 있는 Scratch 폴더를 경로에 추가 (common 모듈을 불러오기 위함)
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from common.layers import *
from common.optimizer import *
from common.trainer import Trainer

# 1. Fashion MNIST 바이너리 데이터 로드 함수
def load_fashion_mnist(dataset_dir):
    print("데이터를 불러오고 정규화하는 중...")
    def _load_images(file_path):
        with gzip.open(file_path, 'rb') as f:
            data = np.frombuffer(f.read(), np.uint8, offset=16)
        return data.reshape(-1, 1, 28, 28)

    def _load_labels(file_path):
        with gzip.open(file_path, 'rb') as f:
            data = np.frombuffer(f.read(), np.uint8, offset=8)
        return data

    x_train = _load_images(os.path.join(dataset_dir, 'train-images-idx3-ubyte.gz'))
    t_train = _load_labels(os.path.join(dataset_dir, 'train-labels-idx1-ubyte.gz'))
    x_test = _load_images(os.path.join(dataset_dir, 't10k-images-idx3-ubyte.gz'))
    t_test = _load_labels(os.path.join(dataset_dir, 't10k-labels-idx1-ubyte.gz'))

    # 픽셀값(0~255)을 0.0~1.0 사이로 정규화
    x_train = x_train.astype(np.float32) / 255.0
    x_test = x_test.astype(np.float32) / 255.0

    return (x_train, t_train), (x_test, t_test)

# 2. 모델 정의
class FashionCNN:
    def __init__(self):
        # 1. 네트워크 용량 확장 (필터 수 증가)
        conv_param_1 = {'filter_num': 24, 'filter_size': 3, 'pad': 1, 'stride': 1}
        conv_param_2 = {'filter_num': 48, 'filter_size': 3, 'pad': 1, 'stride': 1}
        hidden_size = 256 # 은닉층 크기도 원래대로 복구
        output_size = 10
        
        # 2. 가중치 초기화 (He 초기값)
        self.params = {}
        pre_node_nums = np.array([1*3*3, 24*3*3, 48*7*7, hidden_size])
        weight_init_scales = np.sqrt(2.0 / pre_node_nums)

        self.params['W1'] = weight_init_scales[0] * np.random.randn(24, 1, 3, 3)
        self.params['b1'] = np.zeros(24)
        self.params['W2'] = weight_init_scales[1] * np.random.randn(48, 24, 3, 3)
        self.params['b2'] = np.zeros(48)
        self.params['W3'] = weight_init_scales[2] * np.random.randn(48*7*7, hidden_size)
        self.params['b3'] = np.zeros(hidden_size)
        self.params['W4'] = weight_init_scales[3] * np.random.randn(hidden_size, output_size)
        self.params['b4'] = np.zeros(output_size)

        # 3. 계층(Layer) 조립
        self.layers = OrderedDict()
        self.layers['Conv1'] = Convolution(self.params['W1'], self.params['b1'], conv_param_1['stride'], conv_param_1['pad'])
        self.layers['Relu1'] = Relu()
        self.layers['Pool1'] = Pooling(pool_h=2, pool_w=2, stride=2)
        
        self.layers['Conv2'] = Convolution(self.params['W2'], self.params['b2'], conv_param_2['stride'], conv_param_2['pad'])
        self.layers['Relu2'] = Relu()
        self.layers['Pool2'] = Pooling(pool_h=2, pool_w=2, stride=2)
        
        self.layers['Affine1'] = Affine(self.params['W3'], self.params['b3'])
        self.layers['Relu3'] = Relu()
        # 핵심: 교재의 Dropout 계층을 사용하여 과적합 방지 (40% 확률로 뉴런 끄기)
        self.layers['Dropout'] = Dropout(0.4) 
        self.layers['Affine2'] = Affine(self.params['W4'], self.params['b4'])
        
        self.last_layer = SoftmaxWithLoss()

    # 훈련 모드(train_flg)에 따라 Dropout 동작을 다르게 처리
    def predict(self, x, train_flg=False):
        for key, layer in self.layers.items():
            if "Dropout" in key:
                x = layer.forward(x, train_flg)
            else:
                x = layer.forward(x)
        return x

    def loss(self, x, t):
        y = self.predict(x, train_flg=True) # 학습할 때는 Dropout 켜기
        return self.last_layer.forward(y, t)

    def gradient(self, x, t):
        self.loss(x, t) # 순전파
        
        dout = 1
        dout = self.last_layer.backward(dout)

        layers = list(self.layers.values())
        layers.reverse()
        for layer in layers:
            dout = layer.backward(dout)

        grads = {}
        grads['W1'], grads['b1'] = self.layers['Conv1'].dW, self.layers['Conv1'].db
        grads['W2'], grads['b2'] = self.layers['Conv2'].dW, self.layers['Conv2'].db
        grads['W3'], grads['b3'] = self.layers['Affine1'].dW, self.layers['Affine1'].db
        grads['W4'], grads['b4'] = self.layers['Affine2'].dW, self.layers['Affine2'].db
        return grads
        
    def accuracy(self, x, t, batch_size=100):
        if t.ndim != 1 : t = np.argmax(t, axis=1)
        acc = 0.0
        for i in range(int(x.shape[0] / batch_size)):
            tx = x[i*batch_size:(i+1)*batch_size]
            tt = t[i*batch_size:(i+1)*batch_size]
            y = self.predict(tx, train_flg=False) # 평가할 때는 Dropout 끄기 (100% 성능 발휘)
            y = np.argmax(y, axis=1)
            acc += np.sum(y == tt)
        return acc / x.shape[0]

        # 3. 기울기 저장 (핵심: 역전파 시에도 가중치 감소 페널티를 더해줌)
        grads = {}
        grads['W1'] = self.layers['Conv1'].dW + self.weight_decay_lambda * self.params['W1']
        grads['b1'] = self.layers['Conv1'].db
        grads['W2'] = self.layers['Conv2'].dW + self.weight_decay_lambda * self.params['W2']
        grads['b2'] = self.layers['Conv2'].db
        grads['W3'] = self.layers['Affine1'].dW + self.weight_decay_lambda * self.params['W3']
        grads['b3'] = self.layers['Affine1'].db
        grads['W4'] = self.layers['Affine2'].dW + self.weight_decay_lambda * self.params['W4']
        grads['b4'] = self.layers['Affine2'].db
        return grads
        
    def accuracy(self, x, t, batch_size=100):
        if t.ndim != 1 : t = np.argmax(t, axis=1)
        acc = 0.0
        for i in range(int(x.shape[0] / batch_size)):
            tx = x[i*batch_size:(i+1)*batch_size]
            tt = t[i*batch_size:(i+1)*batch_size]
            y = self.predict(tx)
            y = np.argmax(y, axis=1)
            acc += np.sum(y == tt)
        return acc / x.shape[0]

# 3. 데이터 로드 및 훈련 실행
dataset_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset')
(x_train, t_train), (x_test, t_test) = load_fashion_mnist(dataset_dir)

network = FashionCNN()

print("🚀 Scratch 모델 학습을 시작합니다. (주의: CPU 연산이므로 PyTorch보다 오래 걸립니다!)")
# 교재의 Trainer 클래스를 사용하여 쉽게 학습 루프 구성
# epoch 20번, Adam 옵티마이저 사용
trainer = Trainer(network, x_train, t_train, x_test, t_test,
                  epochs=20, mini_batch_size=100,
                  optimizer='Adam', optimizer_param={'lr': 0.001},
                  evaluate_sample_num_per_epoch=None) # 전체 테스트 셋 평가

trainer.train()

# 4. 결과 시각화 및 그래프 저장 (교재 p201)
plt.figure(figsize=(8, 6))
markers = {'train': 'o', 'test': 's'}
x = np.arange(20) # epochs
plt.plot(x, trainer.train_acc_list, marker='o', label='train accuracy', color='blue')
plt.plot(x, trainer.test_acc_list, marker='s', label='test accuracy', color='orange')
plt.xlabel("epochs")
plt.ylabel("accuracy")
plt.ylim(0.7, 1.0)
plt.title('Fashion MNIST CNN Accuracy (Scratch)')
plt.legend(loc='lower right')
plt.grid(True)

# 저장하고 출력띠
save_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'accuracy_graph_scratch.png')
plt.savefig(save_path)
plt.show()

print("✅ Scratch 학습 및 그래프 저장이 완료되었습니다!")