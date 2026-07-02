"""
Painting2Auction — Model Architecture
Siamese CNN (visual similarity) + LSTM (temporal price trend) + Fusion Head

This mirrors the architecture described in Chapter 3 of the project report:
- Siamese CNN: shared-weight CNN branches -> feature embeddings -> Euclidean distance
- LSTM: processes price/year sequence -> temporal features
- Fusion: concatenates visual + temporal features -> Dense layers -> price output
"""

import tensorflow as tf
from tensorflow.keras import layers, Model


IMG_SIZE = 224


def build_cnn_backbone(name="shared_cnn_backbone"):
    """Shared CNN feature extractor used by both Siamese branches (ResNet-style, lightweight)."""
    inp = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Conv2D(32, 3, activation="relu", padding="same")(inp)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(64, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(128, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)

    x = layers.Conv2D(256, 3, activation="relu", padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256, activation="relu")(x)
    embedding = layers.Dense(128, activation=None, name="embedding")(x)

    return Model(inp, embedding, name=name)


def euclidean_distance(vectors):
    x, y = vectors
    sum_sq = tf.reduce_sum(tf.square(x - y), axis=1, keepdims=True)
    return tf.sqrt(tf.maximum(sum_sq, 1e-9))


def build_siamese_model():
    """Siamese CNN: takes a pair of images, returns similarity distance."""
    backbone = build_cnn_backbone()

    input_a = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="painting_a")
    input_b = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="painting_b")

    emb_a = backbone(input_a)
    emb_b = backbone(input_b)

    distance = layers.Lambda(euclidean_distance, name="distance")([emb_a, emb_b])

    siamese_model = Model(inputs=[input_a, input_b], outputs=distance, name="siamese_cnn")
    return siamese_model, backbone


def contrastive_loss(margin=1.0):
    """Standard contrastive loss for training the Siamese CNN (label=1 similar, 0 dissimilar)."""
    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, y_pred.dtype)
        square_pred = tf.square(y_pred)
        margin_square = tf.square(tf.maximum(margin - y_pred, 0))
        return tf.reduce_mean(y_true * square_pred + (1 - y_true) * margin_square)
    return loss


def build_lstm_model(seq_len=10, n_features=2):
    """LSTM branch: processes (price, year) sequences -> temporal feature vector."""
    inp = layers.Input(shape=(seq_len, n_features), name="price_sequence")
    x = layers.LSTM(64, return_sequences=True)(inp)
    x = layers.Dropout(0.2)(x)
    x = layers.LSTM(32)(x)
    x = layers.Dropout(0.2)(x)
    temporal_features = layers.Dense(32, activation="relu", name="temporal_features")(x)

    price_out = layers.Dense(1, activation="linear", name="price_lstm")(temporal_features)

    lstm_model = Model(inp, price_out, name="lstm_price_model")
    lstm_feature_extractor = Model(inp, temporal_features, name="lstm_feature_extractor")
    return lstm_model, lstm_feature_extractor


def build_fusion_model(cnn_backbone, lstm_feature_extractor, seq_len=10, n_features=2):
    """
    Fusion model: combines Siamese CNN visual embedding (for a single painting)
    with LSTM temporal features to predict final auction price.
    """
    img_input = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="painting_image")
    seq_input = layers.Input(shape=(seq_len, n_features), name="price_sequence")

    visual_features = cnn_backbone(img_input)          # (batch, 128)
    temporal_features = lstm_feature_extractor(seq_input)  # (batch, 32)

    fused = layers.Concatenate(name="feature_fusion")([visual_features, temporal_features])
    x = layers.Dense(128, activation="relu")(fused)
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    price_output = layers.Dense(1, activation="linear", name="final_price")(x)

    fusion_model = Model(inputs=[img_input, seq_input], outputs=price_output, name="fusion_model")
    return fusion_model


def build_all_models(seq_len=10, n_features=2):
    """Convenience builder returning siamese, lstm, and fusion models sharing weights correctly."""
    siamese_model, cnn_backbone = build_siamese_model()
    lstm_model, lstm_feature_extractor = build_lstm_model(seq_len, n_features)
    fusion_model = build_fusion_model(cnn_backbone, lstm_feature_extractor, seq_len, n_features)
    return {
        "siamese_model": siamese_model,
        "cnn_backbone": cnn_backbone,
        "lstm_model": lstm_model,
        "lstm_feature_extractor": lstm_feature_extractor,
        "fusion_model": fusion_model,
    }


if __name__ == "__main__":
    models = build_all_models()
    for name, m in models.items():
        print(f"\n=== {name} ===")
        m.summary()
