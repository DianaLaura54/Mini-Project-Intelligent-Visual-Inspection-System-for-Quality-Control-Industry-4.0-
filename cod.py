import os
import sys
import tensorflow as tf

# Dezactivăm mesajele de sistem pentru un output curat în consolă
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'


def create_industrial_inspection_model(input_shape=(224, 224, 3)):
    """
    Arhitectura este IDENTICĂ: 3 straturi de convoluție + straturi dense.
    Folosim tf.keras direct pentru a evita eroarea "tensorflow.keras nu functioneaza".
    """
    model = tf.keras.models.Sequential([
        # Stratul 1
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=input_shape),
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Stratul 2
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),

        # Stratul 3
        tf.keras.layers.Conv2D(128, (3, 3), activation='relu'),
        tf.keras.layers.MaxPooling2D((2, 2)),

        tf.keras.layers.Flatten(),

        # Strat Dens pentru decizie
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.5),

        # Ieșire: Sigmoid (0=OK, 1=Defect)
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])

    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model


if __name__ == "__main__":
    print("-" * 50)
    print("DEMORARE SISTEM AI - CONTROL CALITATE")
    print("-" * 50)

    try:
        # Apelăm funcția - numele trebuie să coincidă!
        industrial_ai = create_industrial_inspection_model()
        industrial_ai.summary()

        print("\n" + "=" * 50)
        print("[SUCCES] Modelul a fost compilat fără erori de import!")
        print("=" * 50)
    except Exception as e:
        print(f"\n[EROARE]: {e}")