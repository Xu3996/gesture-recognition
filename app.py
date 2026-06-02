import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
import numpy as np

# 模型结构（必须和训练时一致）
class DeepCNN(nn.Module):
    def __init__(self, num_classes=6):
        super(DeepCNN, self).__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, 3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(128 * 16 * 16, 256)
        self.fc2 = nn.Linear(256, num_classes)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
    
    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = self.pool(self.relu(self.conv3(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

# 加载模型
@st.cache_resource
def load_model():
    model = DeepCNN()
    model.load_state_dict(torch.load('gesture_model.pth', map_location='cpu'))
    model.eval()
    return model

model = load_model()

# 预处理
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# UI
st.title('手势数字识别系统')
st.write('上传手势图片，识别数字 0-5')

uploaded_file = st.file_uploader("选择图片", type=['jpg', 'png', 'jpeg'])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption='上传的图片', width=200)
    
    # 预测
    input_tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        output = model(input_tensor)
        _, predicted = torch.max(output, 1)
        probs = torch.nn.functional.softmax(output, dim=1)[0]
    
    st.markdown(f"## 预测结果: **{predicted.item()}**")
    
    st.write("各类别概率：")
    for i in range(6):
        st.write(f"数字 {i}: {probs[i]:.2%}")