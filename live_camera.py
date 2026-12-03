import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import torch.nn.functional as F

# ==========================================
# 1. CONFIGURATION (Update these!)
# ==========================================
MODEL_TYPE = "MobileNetV2" # Change to ResNet50, EfficientNetV2, etc. if needed
WEIGHTS_PATH = "best_plant_model.pth"
NUM_CLASSES = 10

# CRITICAL: Replace these with your actual folder names in ALPHABETICAL order!
# Example: ['Blight', 'Common_Rust', 'Healthy', ...]
CLASS_NAMES = [
    "Class_0", "Class_1", "Class_2", "Class_3", "Class_4", 
    "Class_5", "Class_6", "Class_7", "Class_8", "Class_9"
]

# ==========================================
# 2. MODEL SETUP FUNCTION
# ==========================================
def get_model(model_name, num_classes):
    if model_name == "MobileNetV2":
        model = models.mobilenet_v2()
        model.classifier[1] = nn.Linear(model.last_channel, num_classes)
    elif model_name == "ResNet50":
        model = models.resnet50()
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "EfficientNetV2":
        model = models.efficientnet_v2_s()
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    elif model_name == "DenseNet121":
        model = models.densenet121()
        model.classifier = nn.Linear(model.classifier.in_features, num_classes)
    else:
        raise ValueError("Unknown model name.")
    return model

# ==========================================
# 3. INITIALIZATION
# ==========================================
def run_camera():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using Device: {device}")

    # Load Model
    print(f"Loading {MODEL_TYPE} from {WEIGHTS_PATH}...")
    model = get_model(MODEL_TYPE, NUM_CLASSES)
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device, weights_only=True))
    model = model.to(device)
    model.eval() # Set to evaluation mode!

    # Define the exact same transforms used for Validation
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Start the Webcam (0 is usually the built-in laptop camera)
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Camera started! Press 'q' on your keyboard to quit.")

    # ==========================================
    # 4. LIVE VIDEO LOOP
    # ==========================================
    while True:
        # Read a frame from the camera
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame")
            break

        # OpenCV uses BGR colors, but PyTorch expects RGB. We must convert it.
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Convert the numpy array to a PIL Image so PyTorch transforms can handle it
        pil_image = Image.fromarray(rgb_frame)

        # Apply transforms and add a batch dimension (models expect [batch, channels, height, width])
        input_tensor = transform(pil_image).unsqueeze(0).to(device)

        # Run the model
        with torch.no_grad():
            if device.type == 'cuda':
                with torch.amp.autocast('cuda'):
                    outputs = model(input_tensor)
            else:
                outputs = model(input_tensor)
            
            # Calculate probabilities using Softmax
            probabilities = F.softmax(outputs, dim=1)
            confidence, predicted_idx = torch.max(probabilities, 1)

        # Get the class name and confidence score
        pred_class = CLASS_NAMES[predicted_idx.item()]
        conf_score = confidence.item() * 100

        # Draw the results on the original camera frame
        text = f"{pred_class}: {conf_score:.1f}%"
        
        # Choose color based on confidence (Green if > 70%, else Red)
        color = (0, 255, 0) if conf_score > 70 else (0, 0, 255)

        cv2.putText(frame, text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 
                    1.0, color, 2, cv2.LINE_AA)

        # Show the live feed
        cv2.imshow('Plant Disease Detector Live', frame)

        # Wait for 1 millisecond; if the user presses 'q', break the loop
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Clean up
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    run_camera()