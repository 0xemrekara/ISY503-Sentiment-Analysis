
# Electronics Review Sentiment Analysis

**ISY503 Intelligent Systems | Assessment 3 | Group NLP Project**

**Project status:** Completed and deployed

**Live Application:** https://isy503-sentiment-analysis.streamlit.app/

## 1. Project Overview

This project develops a Convolutional Neural Network (CNN) to classify Amazon Electronics product reviews as either "Positive review" or "Negative review".

The system uses the Electronics category of the Johns Hopkins Multi-Domain Sentiment Dataset.

The project covers the complete development process, including data preparation, preprocessing, neural network development, model evaluation, and deployment through a Streamlit web application.

## 2. Dataset and Preprocessing

**Dataset:** Johns Hopkins Multi-Domain Sentiment Dataset (Electronics)

**Source:** http://www.cs.jhu.edu/~mdredze/datasets/sentiment/index2.html

The original dataset contained 2,000 labelled electronics reviews:
- 1,000 positive reviews
- 1,000 negative reviews

Data preparation included:

- Combining review titles and review text.
- Normalising text and removing unnecessary characters.
- Preserving sentiment-related words such as "not" and "never".
- Removing duplicate and invalid reviews where applicable.
- Creating stratified training, validation, and test splits.

The original preprocessing process removed 34 duplicate reviews, leaving 1,966 records.

### Dataset Distribution

| Dataset | Number of Reviews |
|---|---:|
| Training | 1,572 |
| Validation | 195 |
| Original test split | 199 |
| Audited final evaluation set | 198 |

One additional near-duplicate review was excluded during the final evaluation audit. This exclusion is not implemented in the original preprocessing script.

The original data preparation implementation is available in `data/prepare_data.py`.

## 3. CNN Architecture

The sentiment classification model was developed using TensorFlow and Keras.

Its architecture includes:

1. TextVectorization
2. Embedding layer
3. Conv1D layer
4. GlobalMaxPooling1D
5. Dense layer
6. Dropout
7. Sigmoid output layer

TextVectorization converts customer reviews into numerical sequences using a vocabulary learned from the training data.

The embedding layer creates numerical word representations, while the convolutional layer identifies useful patterns in the text.

Global max pooling selects important features, and the final sigmoid layer generates a probability between 0 and 1.

The final model uses:
- Sequence length: 256 tokens
- Conv1D filters: 64
- Dropout rate: 0.5
- Classification threshold: 0.5

Predictions are returned as "Positive review" or "Negative review".

## 4. Model Development and Improvement

Different CNN configurations were evaluated to improve classification performance.

The recorded comparison between Baseline v7 and Candidate v8 is presented below.

| Metric | Baseline v7 | Candidate v8 |
|---|---:|---:|
| Sequence length | 120 | 256 |
| Dropout rate | 0.3 | 0.5 |
| Validation accuracy | 80.51% | 84.62% |
| Validation loss | 0.4103 | 0.3916 |

Candidate v8 achieved higher validation accuracy and lower validation loss. It was selected as the final model based on these results.

Both sequence length and dropout were modified, so the experiment does not isolate the individual effect of either parameter.

## 5. Final Model Evaluation

The selected CNN was evaluated using 198 reviews from the audited test dataset.

### Performance Results

| Metric | Result |
|---|---:|
| Test accuracy | 90.40% |
| Macro F1-score | 0.9039 |
| Correct predictions | 179 |
| Incorrect predictions | 19 |
| Total evaluation samples | 198 |

The model achieved a balanced classification performance across positive and negative reviews.

Training and evaluation outputs are available in:

- `model/results/training_curves.png`
- `model/results/confusion_matrix.png`
- `model/results/test_metrics.txt`
- `model/results/validation_comparison.csv`
- `model/results/selected_v8_training_history.csv`

**Evaluation note:** The test dataset had been examined during earlier development. Therefore, the recorded test performance should be interpreted as exploratory rather than as a completely independent estimate of generalisation performance.

## 6. Repository Structure

```text
ISY503-Sentiment-Analysis/
│
├── data/
│   └── prepare_data.py
│
├── notebooks/
│   └── train_and_evaluate.ipynb
│
├── model/
│   ├── sentiment_model.keras
│   ├── predict.py
│   └── results/
│       ├── training_curves.png
│       ├── confusion_matrix.png
│       ├── test_metrics.txt
│       ├── validation_comparison.csv
│       ├── selected_v8_training_history.csv
│       └── model_info.json
│
├── app.py
├── requirements.txt
└── README.md
```

### Main Components

- **data/prepare_data.py:** Dataset loading, cleaning, filtering, and splitting.
- **notebooks/train_and_evaluate.ipynb:** CNN training and evaluation workflow.
- **model/sentiment_model.keras:** Saved trained CNN model.
- **model/predict.py:** Prediction function used by the application.
- **model/results/:** Model evaluation outputs and figures.
- **app.py:** Final deployed Streamlit application.
- **requirements.txt:** Python dependencies.

## 7. Running the Application

Python 3.12 is recommended for running the application.

### Install Dependencies

From the repository root:

```bash
python -m pip install -r requirements.txt
```

### Launch Streamlit

```bash
streamlit run app.py
```

The application loads the saved Keras model and allows users to enter electronics product reviews.

The interface displays the prediction as either:

- Positive review
- Negative review

Retraining is not required to use the saved model.

### Data Preparation

To reproduce the original data preparation process, install:

```bash
python -m pip install beautifulsoup4 lxml
```

Obtain the original Electronics dataset from the Johns Hopkins Multi-Domain Sentiment Dataset.

Extract the dataset into the directory expected by `data/prepare_data.py`, or update the script's `DATA_ROOT` setting.

Then run:

```bash
python data/prepare_data.py
```

The script generates training, validation, and test CSV files.

The original preprocessing script generates 199 test records. The recorded evaluation of the selected model uses the separately audited 198-record set.

The training notebook can also be executed to train and evaluate a new CNN model. A new training run may produce different results and does not automatically reproduce the previously selected v8 model.

## 8. Limitations and Ethical Considerations

Although the CNN achieved encouraging results, several limitations were identified.

### Language Complexity

Some expressions involving negation, such as "not bad", may be incorrectly classified. The model may also struggle with sarcasm and mixed opinions.

### Dataset Size and Representation

The training dataset contains 1,572 reviews from the Electronics category. This may limit performance on unfamiliar language or other product categories.

### Binary Classification

The model only predicts positive or negative sentiment. Neutral reviews and mixed opinions cannot be represented as a separate class.

### Label Quality

Sentiment labels are based on the original dataset classifications associated with star ratings. These labels may not always reflect the meaning expressed in the review text.

### Ethical Implications

Incorrect classifications could misrepresent customer opinions or lead to inaccurate conclusions about product satisfaction.

Model outputs should therefore be interpreted carefully and should not be used as the sole basis for important decisions.

Potential future improvements include:

- Improving the quality and diversity of labelled data.
- Conducting more systematic error analysis.
- Further hyperparameter tuning.
- Exploring alternative architectures, including pre-trained transformer models.
- Evaluating additional sentiment categories.

These improvements would require additional data preparation, training, and evaluation.

## 9. Group Collaboration and Contributions

The project was initially organised into three workstreams, with responsibilities distributed across the team.

### Kadir Emre Kara

- Project leadership and initial planning.
- Task allocation and coordination.
- GitHub repository organisation.
- CNN architecture and model development.
- Model training and configuration comparison.
- Performance evaluation and analysis.
- Integration of the final Streamlit application with the trained model.
- Deployment of the final application.

### Ezra

- Dataset acquisition and preparation.
- Data preprocessing, cleaning, and filtering.
- Duplicate removal and dataset splitting.
- Data quality checks and documentation.
- Application testing and feedback.
- Coordination and moderation of the final group presentation.
- Coordination of the final assessment submission.

### Mehedi

- Independent development of an alternative Streamlit application implementation.
- Application testing and feedback.
- Preparation of presentation materials.
- Presentation and demonstration of the Streamlit application.

### Integration and Version Control

The final deployed application uses the implementation integrated by Kadir Emre Kara.

Mehedi's alternative Streamlit implementation was developed separately and was not integrated into the deployed version.

The team used GitHub to organise development and maintain version history.

Individual contribution percentages and further details are documented separately in the individual contribution reports submitted for Assessment 3.

## 10. References

Blitzer, J., Dredze, M., & Pereira, F. (2007). Biographies, Bollywood, boom-boxes and blenders: Domain adaptation for sentiment classification. In *Proceedings of the 45th Annual Meeting of the Association for Computational Linguistics* (pp. 440–447). Association for Computational Linguistics. https://aclanthology.org/P07-1056/

Kim, Y. (2014). Convolutional neural networks for sentence classification. In *Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing* (pp. 1746–1751). Association for Computational Linguistics. https://aclanthology.org/D14-1181/

Department of Industry, Science and Resources. (n.d.). *Australia's AI ethics principles*. Australian Government. https://www.industry.gov.au/publications/australias-artificial-intelligence-ethics-framework/australias-ai-ethics-principles

## 11. Project Links

**GitHub Repository:**  
https://github.com/0xemrekara/ISY503-Sentiment-Analysis

**Live Streamlit Application:**  
https://isy503-sentiment-analysis.streamlit.app/

**Original Dataset:**  
http://www.cs.jhu.edu/~mdredze/datasets/sentiment/index2.html
