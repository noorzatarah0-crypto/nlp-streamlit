Student Feedback Sentiment Analysis Using NLP
________________________________________
1. ABSTRACT
Student feedback is essential for improving education quality, but analyzing large amounts of feedback manually is difficult and time-consuming. This project presents a Student Feedback Sentiment Analysis System that automatically classifies student feedback as Positive, Negative, or Neutral.
The system uses Natural Language Processing (NLP) and an LSTM-based deep learning model to understand and analyze text. The trained model is deployed as a Streamlit web application, allowing real-time sentiment prediction. The system helps educational institutions make quick and data-driven decisions.
________________________________________
2. INTRODUCTION
Educational institutions receive a large volume of student feedback about teaching and courses. Manually reviewing this feedback is inefficient and may lead to errors.
Sentiment analysis helps automatically identify opinions expressed in text. In this project, an LSTM (Long Short-Term Memory) model is used because it can understand the sequence and context of words in feedback.
Objectives
•	Analyze student feedback automatically
•	Classify feedback into positive, negative, or neutral
•	Provide an easy-to-use web interface for sentiment prediction
________________________________________
3. SYSTEM OVERVIEW
The system works in the following steps:
1.	Students enter feedback through the web application
2.	The text is cleaned and preprocessed
3.	Feedback is converted into numerical form using tokenization
4.	An LSTM model predicts the sentiment
5.	The result is displayed to the user
This process ensures accurate and fast sentiment analysis.
________________________________________
4. METHODOLOGY
•	Data Collection: Student feedback was collected from surveys and evaluations
•	Preprocessing: Text cleaning and stop-word removal were performed
•	Feature Extraction: Text was converted into numerical sequences using tokenization and embeddings
•	Model Training: An LSTM model was trained to classify sentiments
•	Deployment: The trained model was deployed using Streamlit
________________________________________
5. TOOLS AND TECHNOLOGIES
•	Language: Python
•	Libraries: TensorFlow, Keras, NumPy, Pandas, NLTK, Streamlit
•	Model: LSTM
•	Deployment: Streamlit Web Application
________________________________________
6. RESULTS
The LSTM-based model successfully classified student feedback into positive, negative, and neutral categories with good accuracy. The system handled different feedback lengths and provided reliable predictions in real time.
________________________________________
7. CONCLUSION AND FUTURE WORK
The project successfully implements an automated sentiment analysis system for student feedback. It reduces manual effort and provides accurate results through a simple web interface.
Future Improvements
•	Use advanced models like BERT
•	Support multiple languages
•	Add graphical analysis of feedback trends

