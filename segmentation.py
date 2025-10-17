"""
Semantic Segmentation Implementation
"""

import torch
import torchvision.transforms as T
from torchvision.models.segmentation import deeplabv3_resnet101, DeepLabV3_ResNet101_Weights
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import cv2


class SemanticSegmenter:
    """Semantic segmentation using DeepLab."""
    
    # PASCAL VOC classes
    CLASSES = [
        'background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus',
        'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike',
        'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
    ]
    
    def __init__(self, model='deeplabv3_resnet101', device=None):
        """Initialize segmenter."""
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading {model} model...")
        weights = DeepLabV3_ResNet101_Weights.DEFAULT
        self.model = deeplabv3_resnet101(weights=weights)
        self.model.to(self.device)
        self.model.eval()
        
        self.preprocess = weights.transforms()
        print(f"Model loaded on {self.device}")
    
    def segment_image(self, image_path):
        """Segment an image."""
        # Load image
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        
        # Run segmentation
        with torch.no_grad():
            output = self.model(input_tensor)['out'][0]
        
        # Get class predictions
        predictions = output.argmax(0).cpu().numpy()
        
        return {
            'segmentation': predictions,
            'original_image': np.array(image),
            'num_classes': len(np.unique(predictions))
        }
    
    def visualize_segmentation(self, result, save_path=None):
        """Visualize segmentation results."""
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Original image
        axes[0].imshow(result['original_image'])
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        # Segmentation mask
        axes[1].imshow(result['segmentation'], cmap='tab20')
        axes[1].set_title('Segmentation Mask')
        axes[1].axis('off')
        
        # Overlay
        overlay = result['original_image'].copy()
        mask_colored = plt.cm.tab20(result['segmentation'] / 20.0)[:, :, :3]
        overlay = (overlay * 0.6 + mask_colored * 255 * 0.4).astype(np.uint8)
        axes[2].imshow(overlay)
        axes[2].set_title('Overlay')
        axes[2].axis('off')
        
        if save_path:
            plt.savefig(save_path, bbox_inches='tight', dpi=150)
        else:
            plt.show()
        
        plt.close()
    
    def get_class_masks(self, result):
        """Extract masks for each class."""
        masks = {}
        for class_id in np.unique(result['segmentation']):
            if class_id < len(self.CLASSES):
                class_name = self.CLASSES[class_id]
                masks[class_name] = (result['segmentation'] == class_id)
        return masks


if __name__ == "__main__":
    print("Semantic Segmentation Module")
    print("Usage: segmenter = SemanticSegmenter()")
    print("       result = segmenter.segment_image('image.jpg')")

