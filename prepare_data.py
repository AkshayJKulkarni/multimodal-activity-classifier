import os
import pandas as pd
from sklearn.model_selection import train_test_split
import kagglehub

def load_flickr8k_dataset():
    """Load Flickr8k dataset from kagglehub."""
    # Download dataset
    dataset_path = kagglehub.dataset_download("adityajn105/flickr8k")
    
    # Load captions
    captions_path = os.path.join(dataset_path, "captions.txt")
    images_path = os.path.join(dataset_path, "Images")
    
    # Read captions file
    captions_df = pd.read_csv(captions_path)
    
    # Get unique images and their first caption
    unique_images = captions_df.groupby('image').first().reset_index()
    
    # Create full image paths
    image_paths = [os.path.join(images_path, img) for img in unique_images['image']]
    descriptions = unique_images['caption'].tolist()
    
    return image_paths, descriptions

def create_dataset_csv(output_dir=".", test_size=0.2):
    """Create train/test CSV files from Flickr8k dataset."""
    
    print("Loading Flickr8k dataset...")
    image_paths, descriptions = load_flickr8k_dataset()
    
    # Create dataframe
    df = pd.DataFrame({
        'description': descriptions,
        'image_path': image_paths
    })
    
    # Split into train/test
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=42)
    
    # Save CSV files
    train_path = os.path.join(output_dir, 'train_data.csv')
    test_path = os.path.join(output_dir, 'test_data.csv')
    
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)
    
    print(f"Dataset prepared successfully!")
    print(f"Total samples: {len(df)}")
    print(f"Train samples: {len(train_df)} -> {train_path}")
    print(f"Test samples: {len(test_df)} -> {test_path}")
    
    return train_df, test_df

if __name__ == "__main__":
    # Create the dataset
    train_df, test_df = create_dataset_csv()
    
    # Display sample data
    print("\nSample train data:")
    print(train_df.head())
    
    print("\nSample test data:")
    print(test_df.head())