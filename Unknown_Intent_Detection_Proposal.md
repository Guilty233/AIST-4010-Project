# Recognizing Unsupported Requests in Intent Classification

**Student ID:** 1155214041 **Name:** Liauw Tz Ming

## 1. Problem and motivation

This project investigates whether a text classifier can recognize unsupported requests, especially those that are similar in meaning or wording to supported ones. Instead of classifying every input into a known intent category, the system should label unsupported requests as out-of-scope (OOS).

My interest comes from an interaction with Hang Seng’s chatbot, HARO. I asked about cancelling a subscription but HARO responded with information about repayment deadlines and related fees rather than addressing my question. Although this interaction does not establish whether the request was outside the chatbot’s supported scope, it illustrates how a response can concern a related topic while failing to address the user’s actual request.

My experience motivates the research question: can fine-tuning improve the recognition of unsupported requests while maintaining accurate classification of supported requests?

## 2. Data

I plan to use two public datasets from their authors’ repositories:
- **CLINC150:** According to Larson et al. [1, Section 2], the dataset contains 23,700 requests, including 22,500 supported requests across 150 intents and 1,200 OOS requests. The supported training, validation and test sets contain 15,000, 3,000 and 4,500 examples respectively, and the OOS test set contains 1,000.
- **BANKING77-OOS:** Zhang et al. [2, Section 3] divide the banking intents into 50 supported intents and 27 held-out intents treated as OOS. Their Table 3 reports 5,905 supported training examples and 1,506 supported validation examples. Testing includes 2,000 supported, 1,080 unsupported banking and 1,000 unrelated OOS requests.

**A sample of data:** “create a contact labeled mom” labelled as out-of-scope and “send a text to mom saying i’m on my way” labelled as text[1, Table 1].

I will train using supported examples only and test on both supported and unsupported requests, using the published splits. Main obstacles include ambiguous intent boundaries and the limited variety of OOS examples.

## 3. Proposed methods

I will use a pretrained text model, MiniLM, which converts each request into a numerical representation of its meaning. A classifier uses this representation to predict the requested service. I will compare the following three approaches:

First, I will keep the text model unchanged and train only the classifier to recognize supported intents. This provides a baseline using the model’s existing text representations.

Second, I will fine-tune both the text model and the classifier using supported requests. This allows the representations to adapt to the task. I will investigate whether improving classification also helps the model recognize unsupported requests.

Third, I will add an autoencoder during fine-tuning, following Zhang et al. [3]. It compresses and reconstructs the text representations. I will test whether this constraint improves OOS detection compared with standard fine-tuning. And I will fine-tune the models on supported requests using classification loss and add reconstruction loss for the autoencoder version. Training settings will be selected using supported validation data.

For each approach, I will compare two rejection rules. The first rejects requests when classification confidence is too low. The second rejects requests when their representations are too far from known intent categories. I will adapt the public code from Zhang et al. [3] to MiniLM and evaluate related and unrelated unsupported requests separately. Experiments will run on Kaggle or Colab.

## 4. Evaluation and expected results

I will measure classification accuracy on supported requests and I will set each method’s threshold to accept approximately 95% of supported validation requests to evaluate OOS detection. I will then measure how many unsupported test requests are incorrectly accepted. I will also report the actual acceptance rate of supported test requests.

Results will be presented in a comparison table with selected error examples. I expect semantically similar unsupported requests to be harder to reject. Fine-tuning and autoencoder regularization may improve performance.

## References

[1] Larson, S., et al. (2019). *An evaluation dataset for intent classification and out-of-scope prediction.* [Paper](https://doi.org/10.18653/v1/D19-1131) · [Data](https://github.com/clinc/oos-eval).

[2] Zhang, J., et al. (2022). *Are pre-trained transformers robust in intent classification? A missing ingredient in evaluation of out-of-scope intent detection.* [Paper](https://doi.org/10.18653/v1/2022.nlp4convai-1.2) · [Data](https://github.com/jianguoz/Few-Shot-Intent-Detection).

[3] Zhang, T., et al. (2024). *A new approach for fine-tuning sentence transformers for intent classification and out-of-scope detection tasks.* [Paper](https://doi.org/10.18653/v1/2024.emnlp-industry.68) · [Code](https://github.com/SlangLab-NU/autoencoder-oos).

