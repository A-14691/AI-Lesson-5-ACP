import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical


def build_model(input_shape=(28, 28, 1), activation='relu', optimizer='adam'):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.Conv2D(32, (3, 3), activation=activation, padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation=activation, padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), activation=activation, padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation=activation, padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(256, activation=activation),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(10, activation='softmax'),
    ])

    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


def prepare_data():
    (x_train, y_train), (x_test, y_test) = mnist.load_data()

    x_train = x_train.astype('float32') / 255.0
    x_test = x_test.astype('float32') / 255.0

    x_train = x_train[..., None]
    x_test = x_test[..., None]

    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    return (x_train, y_train), (x_test, y_test)


def get_augmentation_layer():
    return models.Sequential([
        layers.RandomRotation(0.1),
        layers.RandomTranslation(0.08, 0.08),
        layers.RandomZoom(0.08),
        layers.RandomContrast(0.1),
    ], name='augmentation')


def main():
    print('TensorFlow version:', tf.__version__)

    (x_train, y_train), (x_test, y_test) = prepare_data()

    augmentation = get_augmentation_layer()

    model = models.Sequential([
        layers.Input(shape=(28, 28, 1)),
        augmentation,
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.BatchNormalization(),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),

        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.4),
        layers.Dense(10, activation='softmax'),
    ])

    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )

    model.summary()

    checkpoint = callbacks.ModelCheckpoint(
        'mnist_best.h5', monitor='val_accuracy', save_best_only=True, verbose=1
    )
    early_stopping = callbacks.EarlyStopping(
        monitor='val_loss', patience=5, restore_best_weights=True, verbose=1
    )

    history = model.fit(
        x_train,
        y_train,
        batch_size=128,
        epochs=25,
        validation_split=0.12,
        callbacks=[checkpoint, early_stopping],
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=2)
    print(f'Final test loss: {test_loss:.4f}')
    print(f'Final test accuracy: {test_acc:.4f}')

    model.save('mnist_model.h5')
    print('Saved model to mnist_model.h5')

    sample = x_test[:12]
    predictions = model.predict(sample)
    predicted_labels = predictions.argmax(axis=1)
    true_labels = y_test[:12].argmax(axis=1)

    print('Sample predictions:')
    print('Predicted:', predicted_labels)
    print('Actual:   ', true_labels)


if __name__ == '__main__':
    main()
