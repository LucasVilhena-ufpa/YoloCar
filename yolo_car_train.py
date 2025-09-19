from ultralytics import YOLO

# Caminho do arquivo data.yaml dentro do dataset YOLO
# (ele já é gerado quando você exporta para YOLOv8 no Roboflow/LabelImg)
data_yaml = r"C:\Users\Cthulu\Python\yolo_training\Yolo train set.v2i.yolov8\data.yaml"

# Cria modelo YOLOv8 do zero (nano = mais leve, pode trocar por yolov8s.yaml, etc.)
model = YOLO("yolov8n.yaml")

# Treinamento
model.train(
    data=data_yaml,   # dataset
    epochs=50,        # número de épocas (aumente para melhor precisão)
    imgsz=640,        # tamanho da imagem
    batch=16,         # tamanho do batch
    project="runs/train2",  # pasta de saída
    name="street_yolo"    # nome do experimento
)

# O modelo final ficará em:
# C:\Users\Cthulu\Python\runs\train\bedroom_yolo3\weights\best.pt
