# Recognizing Unsupported Requests in Intent Classification

**Author** Liauw Tz Ming · **AIST 4010 milestone**

These are drafting notes for a three-page report. The ten annotations are a reading bank. In your report, weave the papers into the three related-work paragraphs below. If references count toward the three pages, reserve space for the bibliography and use one compact results table.

## 1. Introduction · 20%

- Open with two requests. A supported training example asks “why do you need verification for my identity?” A held-out test example says “i can't verify my identity.” Both mention identity verification. The first asks for a reason, the second describes a failure. A banking assistant that routes both to the same answer may leave the second user stuck.
- If you prefer a personal opening, use your HARO subscription-cancellation interaction. Describe what you asked and the reply you received. Whether HARO officially supported the request was unknown.
- Frame the research question around two objectives. Can fine-tuning help MiniLM reject unsupported requests while preserving its ability to classify supported ones? Does the answer change when unsupported requests use familiar banking language?
- Your contribution is a controlled comparison. Keep the encoder family, data splits and validation acceptance target fixed. Vary the training objective and the rejection rule. This connects the benchmark design of J. Zhang et al. [3] with the reconstruction objective of T. Zhang et al. [10].

## 2. Related work · 25% · Ten papers to discuss

**Paragraph A — How the benchmark determines the difficulty.** Start with general unsupported requests [1], introduce fine-grained banking intents [2], then explain why holding out some banking services creates a more revealing test [3].

1. **Larson et al. (2019), EMNLP-IJCNLP.** The authors introduced CLINC150 to evaluate both intent classification and OOS prediction. Their experiments showed that strong performance on supported requests can coexist with difficulty recognizing unsupported ones. This justifies reporting two outcomes separately in your project. [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/)
2. **Casanueva et al. (2020), NLP4ConvAI.** The authors introduced BANKING77 and evaluated pretrained dual sentence encoders for intent detection. They showed why a single domain can still be challenging when it contains many closely related services. Cite this paper for the original 77-intent corpus and the motivation for a frozen-encoder baseline. [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/)
3. **Jianguo Zhang et al. (2022), NLP4ConvAI.** The authors separated unsupported requests that belong to the same domain from those drawn from outside it. They found that pretrained intent classifiers struggle with held-out intents closely related to supported ones. Your experiment uses their published banking split with the full supported training set and reports the two OOS groups separately. [Are Pre-trained Transformers Robust in Intent Classification? A Missing Ingredient in Evaluation of Out-of-Scope Intent Detection](https://aclanthology.org/2022.nlp4convai-1.2/)

**Paragraph B — What signal should trigger rejection?** Compare output confidence [4] with distance from known classes [5]. Then ask whether each intent should have its own boundary [6]. This leads directly to your simpler comparison of two scores at a common acceptance target.

4. **Hendrycks and Gimpel (2017), ICLR.** Their baseline uses the largest softmax probability as evidence that an input resembles examples the classifier handles correctly. It needs only the classifier output. You test this score directly and can show a confidently accepted OOS example to explain its limitations. [A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks](https://arxiv.org/abs/1610.02136)
5. **Podolskiy et al. (2021), AAAI.** They evaluated distance-based OOD detection with transformers and found Mahalanobis distance competitive. It measures distance from class centers while accounting for feature covariance. Your cosine score asks a related question using only the direction of each intent’s mean embedding, which makes this a conceptual comparison. [Revisiting Mahalanobis Distance for Transformer-Based Out-of-Domain Detection](https://arxiv.org/abs/2101.03778)
6. **Hanlei Zhang, Xu and Lin (2021), AAAI.** They learned a separate acceptance radius around each known intent from labeled examples. This allows a dispersed intent and a tightly clustered intent to have different boundaries. Your detector applies one threshold per dataset, model and rule, so uneven rejection rates across intents would motivate a class-specific follow-up. [Deep Open Intent Classification with Adaptive Decision Boundary](https://arxiv.org/abs/2012.10209)

**Paragraph C — What makes an embedding useful for rejection?** Connect efficient sentence representations [7, 8] to objectives designed for rejecting unfamiliar inputs [9, 10]. Finish by naming the objective you actually tested.

7. **Reimers and Gurevych (2019), EMNLP-IJCNLP.** Sentence-BERT trains encoders to produce sentence vectors that can be compared efficiently with cosine similarity. This gives the rationale for storing one vector per intent and comparing a new request with those vectors. Its semantic-similarity objective also helps explain how requests with different actions can still land close together. [Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks](https://aclanthology.org/D19-1410/)
8. **Wang et al. (2020), NeurIPS.** MiniLM transfers attention patterns and relationships among token value vectors from a larger transformer into a smaller student. Cite it for the compact encoder family. For the exact 384-dimensional sentence model used in your run, cite the checkpoint card alongside the paper. [MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers](https://arxiv.org/abs/2002.10957) · [checkpoint card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
9. **Yunhua Zhou, Liu and Qiu (2022), ACL.** They used nearby supported examples in contrastive training and paired the learned representations with density-based novelty detection. This offers a way to retain local structure within an intent. Your single centroid summarizes all examples of an intent, making local neighborhoods a sensible follow-up if one intent covers several kinds of wording. [KNN-Contrastive Learning for Out-of-Domain Intent Classification](https://aclanthology.org/2022.acl-long.352/)
10. **Tianyi Zhang et al. (2024), EMNLP Industry Track.** The authors added an autoencoder that reconstructs supported sentence embeddings during classifier training. They reported improved OOS precision–recall performance and proposed that reconstruction helps control how widely embeddings spread. Your closest methodological comparison is standard fine-tuning versus this auxiliary loss under the same rejection rule. Your primary metric is false acceptance at a chosen threshold, so state that difference when discussing their findings. [A new approach for fine-tuning sentence transformers for intent classification and out-of-scope detection tasks](https://aclanthology.org/2024.emnlp-industry.68/)

## 3. Data · 15%

| Published split | Supported intents | Supported train / validation / test | Unsupported test |
|---|---:|---:|---|
| CLINC150 [1] | 150 | 15,000 / 3,000 / 4,500 | 1,000 general OOS |
| BANKING77-OOS [2, 3] | 50 of 77 | 5,905 / 1,506 / 2,000 | 1,080 related banking requests from 27 held-out intents and 1,000 general OOS |

Explain what “unsupported” means here. It is relative to the services assigned to the training set. Training and threshold calibration used only supported examples. The identity-verification pair in the introduction illustrates that distinction with actual data. A direct text comparison of the downloaded files found that all 1,000 general OOS texts are shared across the two benchmarks. This limits the independent evidence about general OOS requests. [CLINC150 data](https://github.com/clinc/oos-eval) · [BANKING77-OOS splits](https://github.com/jianguoz/Few-Shot-Intent-Detection/tree/main/Datasets/BANKING77-OOS)

## 4. Approach · 20%

1. Convert each request into a 384-dimensional vector using all-MiniLM-L6-v2. Truncate at 64 tokens, average the non-padding token representations and use a linear head to predict the supported intent.
2. Compare a frozen encoder with a trained head, joint fine-tuning with cross-entropy, and joint fine-tuning with an auxiliary autoencoder. The autoencoder compresses the embedding to 16 dimensions and reconstructs it. Its training loss is 0.9 × classification cross-entropy + 0.1 × mean squared reconstruction error. Both fine-tuned models ran for six epochs. Select the checkpoint by supported validation accuracy, breaking ties by validation loss.
3. For each trained model, score every request two ways. Confidence is the highest predicted class probability. The centroid score is the highest cosine similarity to any supported intent center, computed from normalized training embeddings. The linear head supplies the intent label for both rules. The autoencoder shapes the representations during training.
4. Calibrate each score threshold at the lower fifth percentile of supported validation scores. Accept scores at or above it. Report supported test accuracy before rejection, the fraction of supported test requests accepted, and OOS false-acceptance rate (FAR), the fraction of unsupported requests accepted. Test acceptance can differ from the 95% validation target.

## 5. Preliminary results · 20%

All values below are percentages from the completed full run, seed 42. Each FAR pair gives **confidence / centroid**. Lower FAR is better. The accuracy column is computed on all supported test inputs before rejection.

| Dataset | Encoder training | Supported accuracy | General/unrelated FAR | Related banking FAR |
|---|---|---:|---:|---:|
| CLINC150 | Frozen | 95.27 | 25.80 / 18.90 | — |
| CLINC150 | Fine-tuned | 95.24 | 20.30 / 11.50 | — |
| CLINC150 | Fine-tuned + autoencoder | 95.27 | 20.70 / 10.60 | — |
| BANKING77-OOS | Frozen | 85.65 | 24.40 / 1.30 | 71.67 / 59.91 |
| BANKING77-OOS | Fine-tuned | 85.10 | 9.80 / 2.50 | 53.70 / 43.33 |
| BANKING77-OOS | Fine-tuned + autoencoder | 85.05 | 9.50 / 2.30 | 54.72 / 42.13 |

- **Training evidence.** For the banking autoencoder model, supported validation accuracy increased from 72.18% after epoch 1 to 87.72% after epoch 6. Its supported test accuracy was 85.05%. Distinguish validation progress from the final test result.
- **Largest useful comparison.** On related banking requests, holding the centroid rule fixed, standard fine-tuning reduced FAR from 59.91% to 43.33%. Adding reconstruction brought it to 42.13%, a further 1.20 percentage points. Supported test accuracy moved from 85.65% to 85.10% to 85.05%. Under confidence rejection, reconstruction moved related FAR in the opposite direction, from 53.70% to 54.72%.
- **Interpret the operating point.** The banking autoencoder with centroid rejection accepted 1,893 of 2,000 supported test requests (94.65%), 455 of 1,080 related OOS requests (42.13%) and 23 of 1,000 unrelated OOS requests (2.30%). This is the clearest comparison for your opening question. The frozen centroid model had the lowest unrelated banking FAR (1.30%).
- **Show one failure.** The unsupported identity-verification request in the introduction scored 0.957 against a centroid threshold of 0.612. Both the classifier and nearest centroid pointed to `why_verify_identity`. The shared topic offers a plausible explanation for this individual error. The exported error file selects the highest-scoring false acceptances, so it cannot establish how often this mechanism explains errors overall.
- **Obstacles and next steps.** One seed leaves uncertainty about the small reconstruction effect. Repeat the matched configurations across several seeds and report the variation in the paired FAR differences. To investigate the larger related-OOS gap, save per-request decisions and manually review a random sample of accepted and rejected banking OOS examples. Code each for shared terminology, different requested actions or ambiguous labels.

### From rough points to polished prose

**Keep as your own draft prompt:** Which comparison surprised you? Pick one pair of numbers, say what stayed fixed, explain the trade-off, and connect it to one actual request. Save that first draft separately before editing.

**AI-written example of a polished results paragraph:** “At a threshold calibrated to accept about 95% of supported validation requests, the autoencoder model with centroid rejection accepted 455 of 1,080 unsupported banking requests but only 23 of 1,000 unrelated requests. The difference is visible in a request about being unable to verify an identity. The model routed it to an intent that explains why verification is required. Both requests concern identity checks, but the user needs help completing a step rather than an explanation of its purpose.”

**Local evidence for your draft:** [Comparison table](kaggle_output/oos_results/comparison_table.csv) · [Training history](kaggle_output/oos_results/training_history.csv) · [Error examples](kaggle_output/oos_results/selected_error_examples.csv) · [Run configuration](kaggle_output/oos_results/experiment_config.json).
