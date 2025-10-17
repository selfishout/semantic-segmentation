"""Demo for Semantic Segmentation"""

from segmentation import SemanticSegmenter

def main():
    print("=" * 70)
    print("Semantic Segmentation Demo")
    print("=" * 70)
    
    print("\nInitializing segmenter...")
    segmenter = SemanticSegmenter()
    
    print("\n✓ Ready for semantic segmentation!")
    print("\nUsage:")
    print("  result = segmenter.segment_image('path/to/image.jpg')")
    print("  segmenter.visualize_segmentation(result)")
    
    print("\nSupported classes:")
    print(f"  {', '.join(segmenter.CLASSES)}")

if __name__ == "__main__":
    main()

