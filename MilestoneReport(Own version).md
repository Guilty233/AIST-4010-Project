# Recognizing Unsupported Requests in Intent Classification
## 1. Introduction

Author: Liauw Tz Ming

With the advancements in AI, most online banking services have introduced AI chatbots as a tool to handle customer concerns. However, as a customer used those kind of service, you may encounter some problems such as,  the response of those chatbots may not related to what the customer is asking. The machanism of those chatbot should first predefine certain supported service. By training model to use the customer’s request to select a service or reject the request as unsupported, the chatbot can respond by following the situation of the support service category. 

In fact, those issues occured when those chatbots treat an unsupported request as supported. And those irrelevant reply may also occur when the chatbot mix up with two different supported services. Therefore, in this project, the ultimate goal is minizing the False Acceptance Rate(FAR) of those chatbots while keeping about 95% supported validation acceptance rate. FAR is the percentage of unsupported requests the detector accepts. I selected thresholds that accepted about 95% of supported validation requests. 

## 2. Related Work:
1. Larson et al. (2019) introduced a dataset CLINC150 which includes 150 supported intents across ten domains as well as out-of-scope requests. Their evaluation showed a model can have a high acceptance rate while still recognize wrong in unsupported one to the supported one. This motivates concerning about both supported accuracy and false acceptance rate. 
2. Casanueva et al. (2020) introduced a new challenging dataset BANKING77 to evaluate whether a model can distinguish 77 fine-grained banking intents. They showed that even focus on one domain, it can still be changllenging to identify OOS requests when there are many closely related supported services. 
3. Jianguo Zhang et al. (2022) extended this evaluation by holding out some banking intents and testing whether models could reject requests for those services. I use their held-out banking intents to test whether my detector can reject unsupported requests that still use familiar banking language.
4. Hendrycks and Gimpel (2017) used the highest softmax probability as a baseline score for detecting unfamiliar inputs. I use this score to test whether the classifier’s confidence in its top prediction is sufficient to reject unsupported requests. 
5. Podplskiy et al. (2021) evaluated multiple encoders and methods and concluded the Mahalanobis distance with utterance representaions outperformed other methods. My centroid rule tests a simpler version by measuring cosine similarity to each intent's average training embedding.
6. Hanlei Zhang et al. (2021) proposed a new loss function to set up an appropriate decision boundary to balance the accuracy between known intents and the unkown intents.Motivated by these approaches, I compare classifier confidence with cosine similarity to intent centroids.
7. Reiemrs and Gurevych (2019) presented Sentence-BERT(SBERT) which can derive semantically setence embeddings by using cosine-similarity. 
8. Wang et al. (2020) presented an approach to reduce a large parameters of large(teacher) model into a small (student) model by distillation. I use a MiniLM-based sentence encoder throughout the project so I can compare training methods within the same encoder family.
9. Zhou et al. (2022) proposed a method KNN-contrastive learning which can improve both OOD and IND intent classification performance.
10. Tianyi Zhang et al. (2024) added an autoencoder that reconstructs sentence embeddings. I followed their approach and compare one with reconstruction and one without reconstruction to test whether this approach can reduce FAR or not.

## 3. Data:
CLINC150 is the widely used benchmark dataset for intent classification and out-ofscope (OOS) prediction.  
BANKING77-OOS evaluate the model whether can it reject a request sound like banking when the assistant supports only some banking services. 

| Dataset | Supported intents | Supported train/validation/test | Unsupported test requests |
|-----|-----|-----|-----|
| CLINC150 | 150 | 15,000/3,000/4,500 | 1,000 OOS |
| BANKING77-OOS | 50 of 77 | 5,905 / 1,506 / 2,000 | 1,080 from 27 held-out banking intents and 1,000 unrelated requests |

Unsupported test means when none of the assistant’s predefined services covers the request customer asking for.
The 1,080 held-out banking reqeusts test whether the model recognizes the requests that are OOS with familiar words used. The 1,000 unrelated requests test whether the model can classify those requests into OOS categary. 

## 4. Approach:

The original detector work in going through four steps. 

1. First, MiniLm converts the text into a 384 dimensional embedding, each request represent to a vector. 
2. Then, it predict which supported service this vector assoicated to. 
3. After that, the system will decide whether to accept it. Under the confidence rule, it will take the highest intent probability as the score. Under the centroid rule, it will take the highest cosine similarity value between the request vector and an intent’s average training vector as the score. 
4. Finally, if the score is higher or equal to the rule's threshold, the system will accepts this predicted intent. Otherwise, it will treat this request as out of scope.
   

In the preliminary tests, I compared three versions of model. First, I kept MiniLM frozen and only trained its classification head. Second, I fine-tuned both MiniLM and its classification head. Third,  I added an autoencoder that learns to reconstruct teh request embedding during fine-tuning. The first two test shows the contribution of fine-tuning. And the last test shows whether the reconstruction contributed to the improvement.

On top of this, I wrote a description for each of the 50 supported services in Banking77-OOS. 
I tested two ways to match a customer request: Frozen description matching and a joint request-description encoder. Frozen description matching encodes the request and description i wrote separately and then compares their vectors. The joint encoder reads the request and description together and then learns to score their match. Each method are targeted to have 95% acceptance on supported validation requests.


## 5. Preliminary Results and Limitations:

### Results:
All values below are percentages from the completed full run, seed 42. Each FAR pair gives **confidence / centroid**. Lower FAR is better. The accuracy column is computed on all supported test inputs before rejection.

| Dataset | Encoder training | Supported accuracy | General/unrelated FAR | Related banking FAR |
|---|---|---:|---:|---:|
| CLINC150 | Frozen | 95.27 | 25.80 / 18.90 | — |
| CLINC150 | Fine-tuned | 95.24 | 20.30 / 11.50 | — |
| CLINC150 | Fine-tuned + autoencoder | 95.27 | 20.70 / 10.60 | — |
| BANKING77-OOS | Frozen | 85.65 | 24.40 / 1.30 | 71.67 / 59.91 |
| BANKING77-OOS | Fine-tuned | 85.10 | 9.80 / 2.50 | 53.70 / 43.33 |
| BANKING77-OOS | Fine-tuned + autoencoder | 85.05 | 9.50 / 2.30 | 54.72 / 42.13 |

Under centroid scoring on BANKING77-OOS, the related banking FAR reduced from 59.91% for frozen MiniLM to 43.33% after fine-tuning and then to 42.13% after adding reconstruction. Ordinary fine-tuning reduced related banking FAR by 16.58 percentage points, and reconstruction reduced it by a further 1.20 points. Under confidence scoring, reconstruction actually increased related FAR from 53.70% to 54.72%. For CLINC150, the general FAR reduced from 18.90% to 11.50% to 10.60% across those three methods. 

In our BANKING77-OOS experiment, matching requests to service descriptions did not reduce false acceptance. Frozen description matching accepted 93.80% of supported requests and 77.04% of unsupported banking requests. The joint encoder and the earlier centroid model accepted similar proportions of supported requests (94.55% and 94.65%). However, the joint encoder incorrectly accepted 83.98% of unsupported banking requests, compared with 42.13% for the centroid model.

### Limitations and Next Step:

The first limitation is my current experiment only used one random seed and with only this run, it doesn't show how consistently the improvement made by reconstruction. I would repeat both fine-tuning methods with the same set of seeds to check how consistently reconstruction reduces FAR. 

The second limiation is label inconsistencies in BANKING77-OOS. When I compared BANKING77-OOS with the original BANKING77 dataset, 366 of 5,903 matched training requests (6.20%) had different intent labels. For example, “How can I change my account details?” was labeled edit_personal_details in the original dataset and why_verify_identity in the training split I used. Therefore, the next step I would try is to test how this affected related banking FAR. I would review the training pairs against the original BANKING77 records and correct confirmed mismatches.


## References

1. Larson et al. (2019). [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/). *EMNLP-IJCNLP*.
2. Casanueva et al. (2020). [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/). *NLP4ConvAI*.
3. Jianguo Zhang et al. (2022). [Are Pre-trained Transformers Robust in Intent Classification? A Missing Ingredient in Evaluation of Out-of-Scope Intent Detection](https://aclanthology.org/2022.nlp4convai-1.2/). *NLP4ConvAI*.
4. Hendrycks and Gimpel (2017). [A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks](https://arxiv.org/abs/1610.02136). *ICLR*.
5. Podolskiy et al. (2021). [Revisiting Mahalanobis Distance for Transformer-Based Out-of-Domain Detection](https://arxiv.org/abs/2101.03778). *AAAI*.
6. Hanlei Zhang, Xu and Lin (2021). [Deep Open Intent Classification with Adaptive Decision Boundary](https://arxiv.org/abs/2012.10209). *AAAI*.
7. Reimers and Gurevych (2019). [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/). *EMNLP-IJCNLP*.
8. Wang et al. (2020). [MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers](https://arxiv.org/abs/2002.10957). *NeurIPS*.
9. Yunhua Zhou, Liu and Qiu (2022). [KNN-Contrastive Learning for Out-of-Domain Intent Classification](https://aclanthology.org/2022.acl-long.352/). *ACL*.
10. Tianyi Zhang et al. (2024). [A new approach for fine-tuning sentence transformers for intent classification and out-of-scope detection tasks](https://aclanthology.org/2024.emnlp-industry.68/). *EMNLP Industry Track*.

AI-use disclosure: I used ChatGPT to compile references, suggest wording and compare labels across the two banking datsets.