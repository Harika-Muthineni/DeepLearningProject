import streamlit as st
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# Correct model loading syntax
model = tf.keras.models.load_model('model.h5')

# List of classes
class_name = ['apple', 'banana']

# Streamlit app setup
st.title('Fruit Classifier')
st.write("Upload either an apple or banana")

# File uploader for image files
uploaded_file = st.file_uploader(
    "Choose an image file",
    type=["jpg", "png"]
)

# Check if the user uploaded a file
if uploaded_file is not None:
    # Display the uploaded image
    st.image(uploaded_file, caption='Uploaded Image', use_column_width=True)
    
    # Save the uploaded image temporarily
    with open("temp.png", "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    # Load and preprocess the image for prediction
    img = image.load_img("temp.png", target_size=(150, 150))  # Resize to the model's expected size
    img_array = image.img_to_array(img)  # Convert the image to a numpy array
    img_array = np.expand_dims(img_array, axis=0)  # Add a batch dimension
    img_array /= 255.0  # Normalize the image pixel values

    # Predict the class of the uploaded image
    predictions = model.predict(img_array)
    fruit = class_name[np.argmax(predictions)]  # Get the class with the highest probability
    acc = np.max(predictions) * 100  # Get the prediction confidence as percentage

    # Display the prediction result
    st.success(f"The fruit is a {fruit} with {acc:.2f}% confidence")
