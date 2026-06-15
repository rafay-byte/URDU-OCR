import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import librosa
import pickle
import h5py
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
import warnings
import json
from pathlib import Path

warnings.filterwarnings('ignore')

# Check CUDA availability
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA Memory: {torch.cuda.get_device_properties(0).total_memory / 1024 ** 3:.1f} GB")


class UrduAudioDataset(Dataset):
    def __init__(self, audio_files, labels, audio_dir=None, sr=16000, duration=3.0, augment=False):
        self.audio_files = audio_files  # Now contains full paths
        self.labels = labels
        self.audio_dir = Path(audio_dir) if audio_dir else None
        self.sr = sr
        self.duration = duration
        self.augment = augment
        self.max_len = int(sr * duration)

    def __len__(self):
        return len(self.audio_files)

    def load_audio(self, file_path):
        """Load and preprocess audio file"""
        try:
            # Load audio
            audio, _ = librosa.load(file_path, sr=self.sr, duration=self.duration)

            # Pad or truncate to fixed length
            if len(audio) < self.max_len:
                audio = np.pad(audio, (0, self.max_len - len(audio)), mode='constant')
            else:
                audio = audio[:self.max_len]

            return audio
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return np.zeros(self.max_len)

    def extract_features(self, audio):
        """Extract audio features"""
        features = {}

        # MFCC features
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sr, n_mfcc=13)
        features['mfcc'] = np.mean(mfcc.T, axis=0)

        # Spectral features
        spectral_centroids = librosa.feature.spectral_centroid(y=audio, sr=self.sr)[0]
        features['spectral_centroid'] = np.mean(spectral_centroids)

        spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=self.sr)[0]
        features['spectral_rolloff'] = np.mean(spectral_rolloff)

        # Zero crossing rate
        zcr = librosa.feature.zero_crossing_rate(audio)
        features['zcr'] = np.mean(zcr)

        # Chroma features
        chroma = librosa.feature.chroma_stft(y=audio, sr=self.sr)
        features['chroma'] = np.mean(chroma.T, axis=0)

        # Mel-frequency cepstral coefficients
        mel_spectrogram = librosa.feature.melspectrogram(y=audio, sr=self.sr)
        features['mel'] = np.mean(mel_spectrogram.T, axis=0)

        # Combine all features
        combined_features = np.concatenate([
            features['mfcc'],
            [features['spectral_centroid']],
            [features['spectral_rolloff']],
            [features['zcr']],
            features['chroma'],
            features['mel']
        ])

        return combined_features

    # Fixed __getitem__ method for UrduAudioDataset class
    def __getitem__(self, idx):
        audio_file = self.audio_files[idx]
        label = self.labels[idx]

        # Fix: Use the audio_file directly if it's already a full path
        if Path(audio_file).is_absolute():
            audio_path = Path(audio_file)
        else:
            # Only construct path if audio_file is relative and audio_dir is provided
            if self.audio_dir:
                audio_path = self.audio_dir / audio_file
            else:
                audio_path = Path(audio_file)

        # Load audio
        audio = self.load_audio(audio_path)

        # Extract features
        features = self.extract_features(audio)

        # Data augmentation
        if self.augment and np.random.random() > 0.5:
            # Add noise
            noise_factor = 0.005
            audio = audio + noise_factor * np.random.randn(len(audio))
            features = self.extract_features(audio)

        return {
            'features': torch.FloatTensor(features),
            'audio': torch.FloatTensor(audio),
            'label': torch.LongTensor([label])
        }

class UrduAudioClassifier(nn.Module):
    def __init__(self, input_size, num_classes, hidden_size=512, dropout_rate=0.3):
        super(UrduAudioClassifier, self).__init__()

        # Feature-based classifier
        self.feature_net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_size),
            nn.Dropout(dropout_rate),

            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_size // 2),
            nn.Dropout(dropout_rate),

            nn.Linear(hidden_size // 2, hidden_size // 4),
            nn.ReLU(),
            nn.BatchNorm1d(hidden_size // 4),
            nn.Dropout(dropout_rate),
        )

        # 1D CNN for raw audio
        self.conv_net = nn.Sequential(
            nn.Conv1d(1, 64, kernel_size=80, stride=16),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Dropout(dropout_rate),

            nn.Conv1d(64, 128, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.MaxPool1d(4),
            nn.Dropout(dropout_rate),

            nn.Conv1d(128, 256, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.AdaptiveMaxPool1d(1),
        )

        # Combine features
        self.classifier = nn.Linear(hidden_size // 4 + 256, num_classes)

    def forward(self, features, audio):
        # Process extracted features
        feat_out = self.feature_net(features)

        # Process raw audio
        audio = audio.unsqueeze(1)  # Add channel dimension
        conv_out = self.conv_net(audio)
        conv_out = conv_out.squeeze(-1)  # Remove last dimension

        # Combine features
        combined = torch.cat([feat_out, conv_out], dim=1)

        return self.classifier(combined)


def find_audio_files(base_dir):
    """Find all audio files in directory and subdirectories"""
    audio_extensions = ['.mp3', '.wav', '.flac', '.m4a', '.ogg']
    audio_files = {}

    base_path = Path(base_dir)
    print(f"Searching for audio files in: {base_path.absolute()}")

    for ext in audio_extensions:
        files = list(base_path.rglob(f'*{ext}'))
        for file in files:
            # Store relative path from base_dir and full path
            rel_path = file.relative_to(base_path)
            audio_files[file.name] = file
            audio_files[str(rel_path)] = file
            audio_files[str(rel_path).replace('\\', '/')] = file  # Handle Windows paths

    print(f"Found {len(files)} audio files with extensions: {audio_extensions}")
    return audio_files


def load_dataset(tsv_path, audio_dir):
    """Load dataset from TSV file"""
    print(f"Loading dataset from {tsv_path}")

    # Read TSV file
    df = pd.read_csv(tsv_path, sep='\t')

    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {df.columns.tolist()}")
    print("\nFirst few rows:")
    print(df.head())

    # Auto-detect columns
    audio_col = None
    label_col = None

    for col in df.columns:
        if any(keyword in col.lower() for keyword in ['file', 'path', 'audio', 'wav', 'mp3']):
            audio_col = col
        elif any(keyword in col.lower() for keyword in ['label', 'class', 'category', 'target', 'sentence', 'text']):
            label_col = col

    if audio_col is None:
        audio_col = df.columns[0]
        print(f"Using '{audio_col}' as audio file column")

    if label_col is None:
        label_col = df.columns[1] if len(df.columns) > 1 else df.columns[0]
        print(f"Using '{label_col}' as label column")

    # Clean data
    df = df.dropna(subset=[audio_col, label_col])

    # Find all audio files in directory
    audio_file_map = find_audio_files(audio_dir)

    # Check if audio files exist
    existing_files = []
    found_files = []

    for _, row in df.iterrows():
        audio_file = row[audio_col]
        found = False

        # Try different variations of the filename
        variations = [
            audio_file,
            Path(audio_file).name,  # Just filename
            str(audio_file).replace('.wav', '.mp3'),  # Change extension
            str(audio_file).replace('.mp3', '.wav'),  # Change extension
        ]

        for variation in variations:
            if variation in audio_file_map:
                existing_files.append(True)
                found_files.append(audio_file_map[variation])
                found = True
                break

        if not found:
            existing_files.append(False)
            if len([f for f in existing_files if f]) < 10:  # Only show first 10 warnings
                print(f"Warning: {audio_file} not found")

    # Filter dataframe
    df = df[existing_files].copy()
    print(f"Found {len(df)} audio files out of {len(existing_files)} total")

    if len(df) == 0:
        print("\nNo audio files found! Debugging info:")
        print(f"Audio directory: {Path(audio_dir).absolute()}")
        print(f"Directory exists: {Path(audio_dir).exists()}")

        # List first few files in directory
        audio_dir_path = Path(audio_dir)
        if audio_dir_path.exists():
            print("\nFiles in audio directory:")
            for i, file in enumerate(audio_dir_path.iterdir()):
                if i < 10:  # Show first 10 files
                    print(f"  {file.name}")
                else:
                    print(f"  ... and {len(list(audio_dir_path.iterdir())) - 10} more files")
                    break

        # Show sample filenames from TSV
        print(f"\nSample filenames from TSV:")
        for i in range(min(5, len(df))):
            print(f"  {df.iloc[i][audio_col]}")

        return None, None, None

    # Create mapping of actual file paths
    actual_file_paths = []
    for _, row in df.iterrows():
        audio_file = row[audio_col]
        for variation in [audio_file, Path(audio_file).name,
                          str(audio_file).replace('.wav', '.mp3'),
                          str(audio_file).replace('.mp3', '.wav')]:
            if variation in audio_file_map:
                actual_file_paths.append(str(audio_file_map[variation]))
                break

    # Encode labels
    label_encoder = LabelEncoder()
    df['encoded_labels'] = label_encoder.fit_transform(df[label_col])

    print(f"\nLabel distribution:")
    print(df[label_col].value_counts())

    return actual_file_paths, df['encoded_labels'].values, label_encoder


def load_existing_model(h5_path):
    """Load existing H5 model for reference or transfer learning"""
    try:
        with h5py.File(h5_path, 'r') as f:
            print(f"H5 file structure:")

            def print_structure(name, obj):
                print(name)

            f.visititems(print_structure)
        return True
    except Exception as e:
        print(f"Could not load H5 file: {e}")
        return False


def train_model(model, train_loader, val_loader, num_epochs=10, learning_rate=1e-3):
    """Train the audio model"""

    model = model.to(device)

    # Setup optimizer and loss
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=3)
    criterion = nn.CrossEntropyLoss()

    # Training history
    train_losses = []
    val_losses = []
    val_accuracies = []

    best_val_acc = 0.0

    print(f"Starting training on {device}...")

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        total_train_loss = 0

        train_pbar = tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs} [Train]')
        for batch in train_pbar:
            features = batch['features'].to(device)
            audio = batch['audio'].to(device)
            labels = batch['label'].squeeze().to(device)

            optimizer.zero_grad()

            outputs = model(features, audio)
            loss = criterion(outputs, labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            total_train_loss += loss.item()
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        avg_train_loss = total_train_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # Validation phase
        model.eval()
        total_val_loss = 0
        correct_predictions = 0
        total_predictions = 0

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f'Epoch {epoch + 1}/{num_epochs} [Val]'):
                features = batch['features'].to(device)
                audio = batch['audio'].to(device)
                labels = batch['label'].squeeze().to(device)

                outputs = model(features, audio)
                loss = criterion(outputs, labels)

                total_val_loss += loss.item()

                # Calculate accuracy
                _, predicted = torch.max(outputs, 1)
                total_predictions += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()

        avg_val_loss = total_val_loss / len(val_loader)
        val_accuracy = correct_predictions / total_predictions

        val_losses.append(avg_val_loss)
        val_accuracies.append(val_accuracy)

        scheduler.step(avg_val_loss)

        # Save best model
        if val_accuracy > best_val_acc:
            best_val_acc = val_accuracy
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch,
                'val_accuracy': val_accuracy,
            }, 'best_urdu_audio_model.pth')

        print(f'Epoch {epoch + 1}/{num_epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}')
        print(f'  Val Loss: {avg_val_loss:.4f}')
        print(f'  Val Accuracy: {val_accuracy:.4f}')
        print(f'  Best Val Accuracy: {best_val_acc:.4f}')
        print('-' * 50)

    return train_losses, val_losses, val_accuracies


def plot_training_history(train_losses, val_losses, val_accuracies):
    """Plot training history"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Plot losses
    ax1.plot(train_losses, label='Train Loss', marker='o')
    ax1.plot(val_losses, label='Validation Loss', marker='s')
    ax1.set_title('Training and Validation Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.legend()
    ax1.grid(True)

    # Plot accuracy
    ax2.plot(val_accuracies, label='Validation Accuracy', marker='o', color='green')
    ax2.set_title('Validation Accuracy')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Accuracy')
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.savefig('audio_training_history.png', dpi=300, bbox_inches='tight')
    plt.show()


def main():
    # Configuration
    TSV_PATH = "final_main_dataset.tsv"
    AUDIO_DIR = "limited_wav_files"  # Directory containing audio files
    H5_MODEL_PATH = "model_checkpoint_v2.h5"  # Existing model checkpoint

    BATCH_SIZE = 16
    NUM_EPOCHS = 15
    LEARNING_RATE = 1e-3
    SAMPLE_RATE = 16000
    DURATION = 3.0  # seconds

    # Load existing model info (optional)
    if os.path.exists(H5_MODEL_PATH):
        print("Found existing H5 model checkpoint:")
        load_existing_model(H5_MODEL_PATH)

    # Load dataset
    result = load_dataset(TSV_PATH, AUDIO_DIR)
    if result[0] is None:
        print("Failed to load dataset. Please check file paths and try again.")
        return

    audio_files, labels, label_encoder = result

    from collections import Counter

    # Count class occurrences
    label_counts = Counter(labels)

    # Only keep samples with labels that appear at least twice
    filtered_audio_files = []
    filtered_labels = []
    for file, label in zip(audio_files, labels):
        if label_counts[label] >= 2:
            filtered_audio_files.append(file)
            filtered_labels.append(label)

    # Train/val split (now safe)
    X_train, X_val, y_train, y_val = train_test_split(
        audio_files, labels,
        test_size=0.2,
        random_state=42,
        stratify=None  # Remove this or set to None
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Validation samples: {len(X_val)}")
    # Create datasets
    # In main() function, replace these lines:
    train_dataset = UrduAudioDataset(X_train, y_train, audio_dir=None,  # Changed from AUDIO_DIR to None
                                     sr=SAMPLE_RATE, duration=DURATION, augment=True)
    val_dataset = UrduAudioDataset(X_val, y_val, audio_dir=None,  # Changed from AUDIO_DIR to None
                                   sr=SAMPLE_RATE, duration=DURATION, augment=False)

    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # Get feature size from first sample
    sample_features = train_dataset[0]['features']
    feature_size = sample_features.shape[0]
    num_classes = len(label_encoder.classes_)

    print(f"Feature size: {feature_size}")
    print(f"Number of classes: {num_classes}")
    print(f"Classes: {label_encoder.classes_}")

    # Initialize model
    model = UrduAudioClassifier(feature_size, num_classes)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    # Train model
    train_losses, val_losses, val_accuracies = train_model(
        model, train_loader, val_loader, NUM_EPOCHS, LEARNING_RATE
    )

    # Plot results
    plot_training_history(train_losses, val_losses, val_accuracies)

    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'label_encoder': label_encoder,
        'feature_size': feature_size,
        'num_classes': num_classes,
        'sample_rate': SAMPLE_RATE,
        'duration': DURATION,
        'classes': label_encoder.classes_.tolist()
    }, 'urdu_audio_model_final.pth')

    print("Training completed!")
    print(f"Best validation accuracy: {max(val_accuracies):.4f}")
    print("Models saved: 'best_urdu_audio_model.pth' and 'urdu_audio_model_final.pth'")


def test_audio_model(audio_file_path, model_path='best_urdu_audio_model.pth'):
    """Test trained model on a single audio file"""
    # Load model checkpoint
    checkpoint = torch.load(model_path, map_location=device)

    # You'll need to load the saved model config
    model_config = torch.load('urdu_audio_model_final.pth', map_location=device)

    # Initialize model
    model = UrduAudioClassifier(
        model_config['feature_size'],
        model_config['num_classes']
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    # Load and process audio
    audio, _ = librosa.load(audio_file_path, sr=model_config['sample_rate'],
                            duration=model_config['duration'])

    # Create dataset for single file
    dataset = UrduAudioDataset([audio_file_path], [0], Path(audio_file_path).parent,
                               sr=model_config['sample_rate'], duration=model_config['duration'])

    # Get features
    sample = dataset[0]
    features = sample['features'].unsqueeze(0).to(device)
    audio_tensor = sample['audio'].unsqueeze(0).to(device)

    # Predict
    with torch.no_grad():
        outputs = model(features, audio_tensor)
        probabilities = torch.softmax(outputs, dim=1)
        predicted_class = torch.argmax(probabilities, dim=1).item()

    # Decode prediction
    label_encoder = model_config['label_encoder']
    predicted_label = label_encoder.inverse_transform([predicted_class])[0]
    confidence = probabilities[0][predicted_class].item()

    print(f"Audio file: {audio_file_path}")
    print(f"Predicted class: {predicted_label}")
    print(f"Confidence: {confidence:.4f}")

    return predicted_label, confidence


if __name__ == "__main__":
    # Check CUDA setup
    if not torch.cuda.is_available():
        print("Warning: CUDA not available. Training will be slower on CPU.")

    # Install required packages message
    print("Make sure you have installed: librosa, torch, pandas, scikit-learn, tqdm, h5py")
    print("pip install librosa torch pandas scikit-learn tqdm matplotlib h5py")
    print()

    # Run training
    main()

    # Example usage for testing (uncomment after training)
    # test_audio_model("path_to_test_audio.wav")