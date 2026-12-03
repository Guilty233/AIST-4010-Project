# Recognizing Unsupported Requests in Intent Classification

Liauw Tz Ming · AIST 4010 milestone · AI-polished version

## 1. Introduction

Online banking services use AI chatbots to handle customer concerns. As a customer, you may receive a reply that does not address what you asked. A chatbot has a predefined set of supported services. It classifies the customer’s request and uses the predicted service to choose a response.

An irrelevant reply can occur when the chatbot treats an unsupported request as supported or mixes up two supported services. In this project, my goal is to reduce the false acceptance rate (FAR) while maintaining about 95% acceptance on supported validation requests. FAR is the percentage of unsupported requests the detector accepts.

## 2. Related Work

1. Larson et al. (2019) introduced CLINC150, which includes 150 supported intents across ten domains as well as out-of-scope (OOS) requests. Their evaluation showed that a model can classify supported requests accurately while still accepting unsupported ones. This motivates measuring both supported accuracy and FAR.
2. Casanueva et al. (2020) introduced BANKING77 to evaluate whether a model can distinguish 77 fine-grained banking intents. Even within one domain, closely related services can be difficult to distinguish.
3. Jianguo Zhang et al. (2022) extended this evaluation by holding out some banking intents and testing whether models could reject requests for those services. I use their held-out banking intents to test whether my detector can reject unsupported requests that still use familiar banking language.
4. Hendrycks and Gimpel (2017) used the highest softmax probability as a baseline score for detecting unfamiliar inputs. I use this score to test whether the classifier’s confidence in its top prediction is sufficient to reject unsupported requests.
5. Podolskiy et al. (2021) evaluated multiple encoders and found that Mahalanobis distance worked well for detecting out-of-domain requests. My centroid rule uses a simpler measure, the cosine similarity to each intent’s average training embedding.
6. Hanlei Zhang et al. (2021) proposed a loss function to learn a decision boundary for each known intent. Motivated by these approaches, I compare classifier confidence with cosine similarity to intent centroids.
7. Reimers and Gurevych (2019) presented Sentence-BERT (SBERT), which produces sentence embeddings that can be compared using cosine similarity.
8. Wang et al. (2020) used distillation to transfer knowledge from a larger teacher model to a smaller student model. I use a MiniLM-based sentence encoder throughout the project so I can compare training methods within the same encoder family.
9. Zhou et al. (2022) proposed KNN-contrastive learning to improve both out-of-domain detection and in-domain intent classification.
10. Tianyi Zhang et al. (2024) added an autoencoder that reconstructs sentence embeddings. I followed their approach and compared fine-tuning with and without reconstruction to test whether reconstruction reduces FAR.

## 3. Data

CLINC150 is a benchmark for intent classification and OOS prediction. BANKING77-OOS tests whether a model can reject a request that sounds like banking when the assistant supports only some banking services.

| Dataset | Supported intents | Supported train/validation/test | Unsupported test requests |
|-----|-----|-----|-----|
| CLINC150 | 150 | 15,000/3,000/4,500 | 1,000 OOS |
| BANKING77-OOS | 50 of 77 | 5,905 / 1,506 / 2,000 | 1,080 from 27 held-out banking intents and 1,000 unrelated requests |

A test request is unsupported when it falls outside the assistant’s predefined services. The 1,080 held-out banking requests test whether the model recognizes OOS requests that use familiar banking terms. The 1,000 unrelated requests test whether the model can reject requests from outside the banking domain.

## 4. Approach

The original detector works in four steps.

1. First, MiniLM converts each request into a 384-dimensional embedding.
2. The classification head then predicts which supported service the request belongs to.
3. The detector scores the request. Under the confidence rule, it uses the highest intent probability. Under the centroid rule, it uses the highest cosine similarity between the request vector and an intent’s average training vector.
4. If the score is at or above the rule’s threshold, the system accepts the predicted intent. Otherwise, it treats the request as out of scope.

In the preliminary tests, I compared three versions of the model. First, I kept MiniLM frozen and trained only its classification head. Second, I fine-tuned both MiniLM and its classification head. Third, I added an autoencoder that learns to reconstruct the request embedding during fine-tuning. Comparing the first two versions shows the contribution of fine-tuning. Comparing the last two shows whether reconstruction provides a further improvement.

I also wrote a description for each of the 50 supported services in BANKING77-OOS. I tested two ways to match a customer request to a description. Frozen description matching encodes the request and the description separately and then compares their vectors. The joint encoder reads the request and description together and learns to score their match. For each method, I selected a threshold that accepted about 95% of supported validation requests.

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

Under centroid scoring on BANKING77-OOS, related banking FAR fell from 59.91% for frozen MiniLM to 43.33% after fine-tuning and then to 42.13% after adding reconstruction. Ordinary fine-tuning reduced related banking FAR by 16.58 percentage points, and reconstruction reduced it by a further 1.20 points. Under confidence scoring, reconstruction increased related FAR from 53.70% to 54.72%. For CLINC150, general FAR under centroid scoring fell from 18.90% to 11.50% to 10.60% across those three methods. 

In my BANKING77-OOS experiment, matching requests to service descriptions did not reduce false acceptance. Frozen description matching accepted 93.80% of supported requests and 77.04% of unsupported banking requests. The joint encoder and the earlier centroid model accepted similar proportions of supported requests (94.55% and 94.65%). However, the joint encoder incorrectly accepted 83.98% of unsupported banking requests, compared with 42.13% for the centroid model.

### Limitations and Next Steps

The first limitation is that I used only one random seed. The improvement from reconstruction may vary across runs. I would repeat both fine-tuning methods with the same set of seeds to check how consistently reconstruction reduces FAR. 

The second limitation concerns label inconsistencies in BANKING77-OOS. When I compared BANKING77-OOS with the original BANKING77 dataset, 366 of 5,903 matched training requests (6.20%) had different intent labels. For example, “How can I change my account details?” was labeled edit_personal_details in the original dataset and why_verify_identity in the training split I used. My next step is to test how these differences affect related banking FAR. I would review the training pairs against the original BANKING77 records and correct confirmed mismatches.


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

## AI-use disclosure

I used ChatGPT to polish wording and grammar in Sections 1–5. In Section 2, it also suggested wording for the papers and helped format the references. In Section 5, it helped interpret the notebook results and compare labels across the two banking datasets.

**Prompt for this polished version**

> Help me refine the wordings and organize better from my own version to AIpolished.md.
