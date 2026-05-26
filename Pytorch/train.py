import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

# 1. 맥북 gpu 사용 설정했음
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"✅ 사용 중인 연산 장치: {device}")

# 2. 데이터 변환 및 로드
train_transform = transforms.Compose([
    transforms.RandomHorizontalFlip(), # 핵심: 이미지를 랜덤하게 뒤집어 데이터 뻥튀기 효과
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# 테스트용: 원본 그대로 평가해야 하므로 반전 없음
test_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

train_dataset = datasets.FashionMNIST(root='./data', train=True, download=True, transform=train_transform)
test_dataset = datasets.FashionMNIST(root='./data', train=False, download=True, transform=test_transform)

train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

# 3. CNN 모델 정의
class FashionCNN(nn.Module):
    def __init__(self):
        super(FashionCNN, self).__init__()
        # 첫 번째 특징 추출 (1채널 -> 64채널로 확대)
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        # 두 번째 특징 추출 (64채널 -> 128채널로 확대)
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2, 2)
        )
        # 분류기
        self.fc1 = nn.Linear(128 * 7 * 7, 512) # 채널이 늘어났으므로 입력 크기 변경
        self.drop = nn.Dropout(0.4) # 드롭아웃 비율을 0.3 -> 0.4로 올려 과적합 강력 방지
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.view(out.size(0), -1)
        out = torch.relu(self.fc1(out))
        out = self.drop(out)
        out = self.fc2(out)
        return out

model = FashionCNN().to(device)

# 4. 손실 함수 및 옵티마이저 (Adam)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 학습 기록 저장용 리스트 (그래프 출력용)
train_acc_history = []
test_acc_history = []

# 5. 모델 학습 및 평가 (20번 반복. 15번 반복했더니 그 머냐 정확도가 좀 낮아서 20번으로 늘렸음!!!)
num_epochs = 20

print("🚀 학습을 시작합니다. (약 1~3분 소요)")
for epoch in range(num_epochs):
    # --- 훈련(Train) 단계 ---
    model.train()
    correct_train = 0
    total_train = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()      # 기울기 초기화
        outputs = model(images)    # 예측
        loss = criterion(outputs, labels) # 오차 계산
        loss.backward()            # 역전파
        optimizer.step()           # 가중치 업데이트
        
        _, predicted = torch.max(outputs.data, 1)
        total_train += labels.size(0)
        correct_train += (predicted == labels).sum().item()
        
    train_acc = 100 * correct_train / total_train
    train_acc_history.append(train_acc)
    
    # --- 테스트(Test) 단계 ---
    model.eval()
    correct_test = 0
    total_test = 0
    
    with torch.no_grad(): # 평가할 때는 역전파를 하지 않음
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total_test += labels.size(0)
            correct_test += (predicted == labels).sum().item()
            
    test_acc = 100 * correct_test / total_test
    test_acc_history.append(test_acc)
    
    # 에폭마다 로그 출력 (과제제출)
    print(f"Epoch [{epoch+1}/{num_epochs}] | Train Acc: {train_acc:.2f}% | Test Acc: {test_acc:.2f}%")

# 6. 결과 시각화 (그래프 제출용)
plt.figure(figsize=(8, 6))
plt.plot(train_acc_history, label='Train Accuracy', marker='o')
plt.plot(test_acc_history, label='Test Accuracy', marker='x')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.title('Fashion MNIST CNN Accuracy (PyTorch)')
plt.legend()
plt.grid(True)
plt.savefig('Pytorch/accuracy_graph.png') # Pytorch 폴더에 그래프 이미지 파일로 자동 저장
plt.show()

print("✅ 학습이 완료되었습니다! 팝업된 그래프를 확인하거나, 저장된 png 파일을 확인해 보세요.")