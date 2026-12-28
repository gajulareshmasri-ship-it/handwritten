import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

digits = load_digits()
X = digits.data       # Images numbers ga
y = digits.target     # Answer 0 to 9
images = digits.images

print("Total Images:", X.shape)
print("Image Size:", images[0].shape)

plt.figure(figsize=(10, 4))
for i in range(10):
    plt.subplot(2, 5, i+1)
    plt.imshow(images[i], cmap='gray')
    plt.title(f"Digit: {y[i]}")
    plt.axis('off')
plt.suptitle("Handwritten Digits Samples")
plt.show()

X = X / 16.0

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Train Samples:", X_train.shape)
print("Test Samples:", X_test.shape)

print("\nTraining Model...")
model = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=500, random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest Accuracy: {acc*100:.2f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
plt.imshow(cm, cmap='Blues')
plt.colorbar()
plt.xticks(range(10))
plt.yticks(range(10))
plt.xlabel('Predicted Digit')
plt.ylabel('Actual Digit')
plt.title('Confusion Matrix - Handwritten Digits')
for i in range(10):
    for j in range(10):
        plt.text(j, i, cm[i, j], ha='center', va='center', fontsize=8)
plt.show()

sample = X_test[0].reshape(1, -1)
prediction = model.predict(sample)[0]
print(f"\nActual Digit: {y_test[0]}")
print(f"Predicted Digit: {prediction}")

plt.imshow(X_test[0].reshape(8, 8), cmap='gray')
plt.title(f"Predicted: {prediction}")
plt.axis('off')
plt.show()