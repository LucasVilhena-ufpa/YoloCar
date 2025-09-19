import cv2
import numpy as np
from ultralytics import YOLO
import os
from collections import defaultdict

class YOLODetector:
    def __init__(self, model_path):
        """
        Inicializa o detector YOLO
        
        Args:
            model_path: Caminho para o arquivo .pt do modelo treinado
        """
        self.model = YOLO(model_path)
        self.class_names = ['bicicleta', 'carro', 'moto', 'pessoa']
        self.track_history = defaultdict(lambda: [])
        self.target_size = (1080, 720)  # Tamanho alvo para redimensionamento
        
    def preprocess_image(self, image):
        """
        Pré-processa a imagem redimensionando diretamente para 640x640
        
        Args:
            image: Imagem original
            
        Returns:
            image_resized: Imagem redimensionada para 640x640
            original_size: Tamanho original da imagem (width, height)
        """
        # Obter dimensões originais
        original_size = image.shape[1], image.shape[0]  # (width, height)
        
        # Redimensionar diretamente para 640x640
        image_resized = cv2.resize(image, self.target_size, interpolation=cv2.INTER_LINEAR)
        
        return image_resized, original_size
    
    def postprocess_detections(self, boxes, original_size):
        """
        Ajusta as coordenadas das bounding boxes para o tamanho original
        
        Args:
            boxes: Caixas delimitadoras detectadas
            original_size: Tuple com tamanho original (width, height)
            
        Returns:
            adjusted_boxes: Caixas ajustadas para o tamanho original
        """
        original_w, original_h = original_size
        scale_x = original_w / 640.0
        scale_y = original_h / 640.0
        
        adjusted_boxes = []
        
        for box in boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            
            # Ajustar escala para o tamanho original
            x1 = int(x1 )
            y1 = int(y1 )
            x2 = int(x2 )
            y2 = int(y2 )
            
            # Garantir que as coordenadas estão dentro dos limites da imagem
            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(x2, original_w)
            y2 = min(y2, original_h)
            
            adjusted_boxes.append((x1, y1, x2, y2, box.cls[0], box.conf[0]))
        
        return adjusted_boxes
    
    def detect_image(self, image_path, output_path=None, conf_threshold=0.5):
        """
        Detecta objetos em uma imagem com redimensionamento para 640x640
        
        Args:
            image_path: Caminho da imagem de entrada
            output_path: Caminho para salvar a imagem com detecções
            conf_threshold: Limite de confiança para detecções
        """
        # Ler imagem
        original_image = cv2.imread(image_path)
        if original_image is None:
            print(f"Erro: Não foi possível carregar a imagem {image_path}")
            return
        
        # Salvar dimensões originais
        original_h, original_w = original_image.shape[:2]
        
        # Pré-processamento: redimensionar para 640x640
        processed_image, original_size = self.preprocess_image(original_image)
        
        # Realizar detecção na imagem processada
        results = self.model(processed_image, conf=conf_threshold)
        
        # Contador de objetos
        count = {cls: 0 for cls in self.class_names}
        
        # Processar resultados
        for result in results:
            boxes = result.boxes
            if boxes is not None and len(boxes) > 0:
                # Ajustar coordenadas para o tamanho original
                adjusted_boxes = self.postprocess_detections(boxes, original_size)
                
                for x1, y1, x2, y2, cls_id, conf in adjusted_boxes:
                    cls_id = int(cls_id)
                    conf = float(conf)
                    
                    # Atualizar contador
                    if cls_id < len(self.class_names):
                        class_name = self.class_names[cls_id]
                        count[class_name] += 1
                    
                    # Desenhar bounding box na imagem original
                    cv2.rectangle(processed_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    
                    # Adicionar label
                    label = f"{class_name}: {conf:.2f}"
                    cv2.putText(processed_image, label, (x1, y1 - 10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        # Adicionar contador na imagem
        y_offset = 30
        for cls, cnt in count.items():
            text = f"{cls}: {cnt}"
            cv2.putText(processed_image, text, (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            y_offset += 30
        
        # Adicionar informação de redimensionamento
        info_text = f"Original: {original_w}x{original_h} | Redimensionado: 640x640"
        cv2.putText(processed_image, info_text, (10, original_h - 20), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Salvar ou mostrar resultado
        if output_path:
            cv2.imwrite(output_path, processed_image)
            print(f"Imagem salva em: {output_path}")
        else:
            cv2.imshow('Detecção', processed_image)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        
        return count
    
    def detect_video(self, video_path, output_path=None, conf_threshold=0.5):
        """
        Detecta objetos em um vídeo com redimensionamento para 640x640
        
        Args:
            video_path: Caminho do vídeo ou RTSP URL
            output_path: Caminho para salvar o vídeo processado
            conf_threshold: Limite de confiança para detecções
        """
        # Abrir vídeo
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"Erro: Não foi possível abrir o vídeo {video_path}")
            return
        
        # Obter propriedades do vídeo original
        original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        
        # Configurar saída de vídeo se necessário
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (original_width, original_height))
        
        frame_count = 0
        print("Processando vídeo... Pressione 'q' para sair.")
        print(f"Redimensionando cada frame de {original_width}x{original_height} para 640x640")
        
        while True:
            ret, original_frame = cap.read()
            if not ret:
                break
            
            # Pré-processamento: redimensionar para 640x640
            processed_frame, original_size = self.preprocess_image(original_frame)
            
            # Realizar detecção a cada frame 
            if frame_count % 1 == 0:
                results = self.model(processed_frame, conf=conf_threshold)
                
                # Contador de objetos
                count = {cls: 0 for cls in self.class_names}
                
                # Processar resultados
                for result in results:
                    boxes = result.boxes
                    if boxes is not None and len(boxes) > 0:
                        # Ajustar coordenadas para o tamanho original
                        adjusted_boxes = self.postprocess_detections(boxes, original_size)
                        
                        for x1, y1, x2, y2, cls_id, conf in adjusted_boxes:
                            cls_id = int(cls_id)
                            conf = float(conf)
                            
                            # Atualizar contador
                            if cls_id < len(self.class_names):
                                class_name = self.class_names[cls_id]
                                count[class_name] += 1
                            
                            # Desenhar bounding box no frame original
                            cv2.rectangle(processed_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                            
                            # Adicionar label
                            label = f"{class_name}: {conf:.2f}"
                            cv2.putText(processed_frame, label, (x1, y1 - 10), 
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Adicionar contador no frame
                y_offset = 30
                for cls, cnt in count.items():
                    text = f"{cls}: {cnt}"
                    cv2.putText(processed_frame, text, (10, y_offset), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
                    y_offset += 30
                
                # Adicionar informação de processamento
                info_text = f"Frame: {frame_count} | Size: 640x640"
                cv2.putText(processed_frame, info_text, (10, original_height - 20), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Mostrar frame
            cv2.imshow('Detecção em Vídeo', processed_frame)
            
            # Salvar frame se necessário
            if output_path:
                out.write(processed_frame)
            
            # Sair com 'q'
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            frame_count += 1
        
        # Liberar recursos
        cap.release()
        if output_path:
            out.release()
        cv2.destroyAllWindows()
    
    def detect_rtsp(self, rtsp_url, conf_threshold=0.5):
        """
        Detecta objetos em stream RTSP com redimensionamento para 640x640
        
        Args:
            rtsp_url: URL do stream RTSP
            conf_threshold: Limite de confiança para detecções
        """
        print(f"Conectando ao stream RTSP: {rtsp_url}")
        self.detect_video(rtsp_url, conf_threshold=conf_threshold)

# Função principal
def main():
    # Caminho para os pesos treinados (ajuste conforme necessário)
    model_path = r"C:\Users\Cthulu\Python\runs\train2\street_yolo\weights\best.pt"
    
    # Verificar se o modelo existe
    if not os.path.exists(model_path):
        print(f"Modelo não encontrado em: {model_path}")
        print("Execute primeiro o treinamento ou verifique o caminho.")
        return
    
    # Inicializar detector
    detector = YOLODetector(model_path)
    
    while True:
        detector.model.info()  # Mostrar informações do modelo
        print("\n=== MENU DE DETECÇÃO ===")
        print("1. Detectar em imagem")
        print("2. Detectar em vídeo")
        print("3. Detectar em stream RTSP")
        print("4. Sair")
        
        choice = input("Escolha uma opção (1-4): ")
        
        if choice == '1':
            image_path = input("Caminho da imagem: ")
            output_path = input("Caminho de saída (opcional): ") or None
            detector.detect_image(image_path, output_path)
        
        elif choice == '2':
            video_path = input("Caminho do vídeo: ")
            output_path = input("Caminho de saída (opcional): ") or None
            detector.detect_video(video_path, output_path)
        
        elif choice == '3':
            rtsp_url = input("URL do stream RTSP: ")
            detector.detect_rtsp(rtsp_url)
        
        elif choice == '4':
            print("Saindo...")
            break
        
        else:
            print("Opção inválida!")

if __name__ == "__main__":
    main()