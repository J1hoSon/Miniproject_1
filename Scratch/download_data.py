# Scratch/download_data.py
import os
import urllib.request

# 다운로드할 URL 기본 주소와 파일 이름들
base_url = "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
files = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz"
]

# 저장할 디렉토리 설정
save_dir = "./Scratch/dataset"
os.makedirs(save_dir, exist_ok=True)

print("다운로드를 시작합니다...")
for file in files:
    file_path = os.path.join(save_dir, file)
    if not os.path.exists(file_path):
        print(f"다운로드 중: {file}")
        urllib.request.urlretrieve(base_url + file, file_path)
    else:
        print(f"이미 존재함: {file}")

print("✅ Fashion MNIST 데이터 다운로드 완료!")