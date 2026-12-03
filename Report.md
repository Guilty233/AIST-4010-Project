# When should a banking assistant reject a request?
**A controlled evaluation of MiniLM intent detection**  
Liauw Tz Ming · AIST 4010 · December 2026

## Abstract

A banking assistant can recognize the topic of a request and still route it to a service that cannot perform the requested action. I study this failure by comparing three ways to train MiniLM and two rules for accepting its predictions. Every threshold is calibrated to accept approximately 95% of supported validation requests. On 1,080 requests for held-out banking services, fine-tuning reduced false acceptance under nearest-centroid rejection from 59.91% to 43.33% in the initial run. Adding an embedding reconstruction loss reduced it to 42.13%. Across three Kaggle seeds, reconstruction reduced false acceptance with centroid scoring by 1.91 percentage points on average and increased it with confidence scoring by 0.83 points. Local repetitions yielded smaller, mixed changes. The clearest improvement came from adapting the encoder to supported intents. The smaller contribution of reconstruction depended on how requests were scored and where training was repeated.

## 1  Introduction

I asked a banking chatbot how to stop a recurring Adobe charge when I could no longer access my subscription account. Its reply explained what would happen if I paid late. Both messages concerned a charge, but they concerned different actions. I could not determine whether the chatbot supported cancellation. The exchange motivates a narrower, testable question about routing a request before an assistant generates a reply.

A closed-set classifier chooses among known services even when none can help. An assistant therefore needs two decisions. Which supported service best matches the request? Is the match strong enough to act on? Evaluating only the first decision overlooks unsupported requests. Evaluating only rejection rewards a system that turns everyone away. I hold the target acceptance of supported validation requests fixed and measure how many unsupported requests pass through this gate.

The study separates three questions. How much does updating a pretrained encoder help over training only its classifier? Does adding reconstruction to fine-tuning change the answer under two common rejection rules? How much harder is it to reject an unfamiliar service when its vocabulary still belongs to banking? The contribution is a controlled empirical comparison with a paired analysis of individual decisions. The broad benchmark establishes the reference performance. The banking split then isolates requests that a coarse topic detector would have good reason to accept.

![Related and unrelated banking false acceptance by training variant](banking_far.png)

**Figure 1.** At the same validation acceptance target, requests for held-out banking services passed the centroid gate much more often than unrelated requests. Each value is from the initial seed-42 run.

<!-- page -->

## 2  Related work

**What counts as unsupported?** Larson et al. [1] introduced CLINC150 with both supported intents and explicit out-of-scope (OOS) examples. Its two evaluation tasks motivate reporting supported accuracy alongside rejection. Casanueva et al. [2] introduced BANKING77, where many fine-grained intents share a single domain. Jianguo Zhang et al. [3] used held-out services to expose a weakness in OOS evaluation: performance on unrelated queries can hide failures on unsupported queries from the same domain. I use their published banking partitions and report both groups separately. The difficulty of same-domain rejection is an established observation. My question is how that difficulty changes with training and scoring.

**What does a sentence vector represent?** Reimers and Gurevych [4] trained sentence encoders that allow sentences to be compared by cosine similarity. Wang et al. [5] developed MiniLM through transformer distillation, reducing the cost of adapting an encoder. These ideas play different roles here. The public all-MiniLM-L6-v2 checkpoint supplies the initial sentence representation [11]. The frozen condition measures how useful its geometry already is, and the fine-tuned conditions test what changes when the encoder receives service labels.

**How can a classifier reject a request?** Hendrycks and Gimpel [6] established maximum softmax probability as a simple detection baseline. Its appeal here is that the classifier already produces this score. Lee et al. [7] instead used class-conditional feature distributions and Mahalanobis distance, so covariance affects which examples appear close. Hanlei Zhang et al. [8] learned a separate decision boundary for each known intent. I use a simpler geometric rule: cosine similarity to the nearest class mean and one validation-calibrated cutoff. This lets both scores see the same trained representation and the same supported validation examples. A difference in FAR can then be traced to the choice of score and its calibrated cutoff.

**Can training make rejection easier?** Tianyi Zhang et al. [9] proposed reconstructing in-scope embeddings during classifier fine-tuning to constrain their spread. I adapt that objective to MiniLM and compare it with ordinary fine-tuning. A different approach is to score text pairs directly. Jianguo Zhang et al. [10] transferred natural-language inference to matching a query against example utterances. My exploratory banking comparison uses a written service description as the second text. The main experiment asks which familiar-looking requests survive rejection after these design choices. It does not establish priority for the reconstruction loss, the benchmark split, or either rejection score.

## 3  Data

**Table 1. Examples used in the experiments.** The first two columns contain supported requests only. OOS training and validation examples available from the dataset authors are excluded.

| Dataset | Train | Validation | Supported test | OOS test |
| --- | ---: | ---: | ---: | ---: |
| CLINC150 · 150 intents | 15,000 | 3,000 | 4,500 | 1,000 general |
| BANKING77-OOS · 50 intents | 5,905 | 1,506 | 2,000 | 1,080 related + 1,000 unrelated |

CLINC150 covers multiple domains [1]. BANKING77-OOS uses 50 supported banking intents and treats 27 held-out banking intents as related OOS [3]. For example, explaining the reason for identity verification is supported, while helping someone who cannot complete verification is outside the supported set in the example examined here. Each test denominator in Table 1 is kept separate. These counts describe benchmark composition and do not estimate the frequency of unsupported requests in a deployed assistant.

<!-- page -->

## 4  Approach

**Representation and training.** The tokenizer truncates each request to 64 tokens. MiniLM produces a vector for each token. I average the vectors over positions selected by the attention mask to obtain a 384-dimensional request embedding. A linear classifier predicts one of the supported intent labels. The frozen baseline caches pretrained embeddings and trains the head with cross-entropy. Standard fine-tuning updates both the head and encoder. The third variant adds an autoencoder with widths 384–256–64–16–64–256–384, tanh hidden layers and a linear output. Its training loss is 0.9 times classification cross-entropy plus 0.1 times mean squared error between the embedding and its reconstruction. Gradients flow through the embedding in both terms. The rejection rules use the original embedding or classifier output.

**Two ways to score the same request.** For confidence, I take the largest softmax probability. For centroid scoring, I first scale every supported training embedding to unit length, average these vectors within each intent, and normalize each class mean. The score is the largest cosine similarity between the request and any normalized mean. Both rules retain the linear classifier’s predicted label. Thus the nearest centroid determines whether a request passes the similarity gate even if another intent wins the classifier vote.

**Calibration and metrics.** For each dataset, model and rule, I sort its supported validation scores and use the lower empirical fifth percentile as the cutoff. A score equal to the cutoff is accepted. I apply that cutoff unchanged to all test groups for the same setting. FAR is the number of accepted OOS requests divided by all OOS requests in that group. Supported acceptance counts all accepted supported examples, including incorrect routes. Supported accuracy counts correct classifier predictions over the full supported test set, before rejection. For ranking metrics, I negate the support score, treat OOS as positive and compare each OOS group separately with supported test requests.

**Training details.** The frozen head uses AdamW for 30 epochs with learning rate 0.002 and batches of 512 cached embeddings. Fine-tuning uses 6 epochs, batches of 64, encoder learning rate 0.00002, and head and autoencoder learning rate 0.0005. Weight decay is 0.01. Fine-tuning uses 10% linear warmup followed by linear decay, gradient clipping at norm 1 and CUDA mixed precision on GPU. The classifier includes dropout with probability 0.1. I retain the epoch with the highest supported validation accuracy, breaking ties by lower validation loss. The initial comparison uses seed 42. Banking repetitions use seeds 42, 43 and 44. Dataset revisions and rerun commands accompany the code.

## 5  Experiments

**Table 2. Initial test results at seed 42 (%).** For each training variant, one model was trained per dataset. Each pair of rows applies two gates to those same models. FAR is better when lower. Columns headed “accept” use only supported test requests.

| Training | Gate | CLINC accept | CLINC FAR | Bank accept | Related FAR | Unrelated FAR |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Frozen | Confidence | 95.62 | 25.80 | 94.45 | 71.67 | 24.40 |
| Frozen | Centroid | 95.53 | 18.90 | 94.45 | 59.91 | 1.30 |
| Fine-tuned | Confidence | 94.98 | 20.30 | 94.85 | 53.70 | 9.80 |
| Fine-tuned | Centroid | 94.89 | 11.50 | 94.60 | 43.33 | 2.50 |
| + reconstruction | Confidence | 94.91 | 20.70 | 95.15 | 54.72 | 9.50 |
| + reconstruction | Centroid | 94.64 | 10.60 | 94.65 | 42.13 | 2.30 |

<!-- page -->

### 5.1  Which training change contributed most?

With centroid rejection, the frozen banking model accepted 647 of the 1,080 related OOS requests. Standard fine-tuning accepted 468, a net reduction of 179 errors. Reconstruction accepted 455, a further net reduction of 13. The largest change therefore came from ordinary fine-tuning. The same ordering appeared on CLINC150 under the centroid rule. An important exception appears in the last column of Table 2: the frozen centroid model already rejected 98.70% of unrelated requests, slightly more than either fine-tuned model. An aggregate OOS rate would obscure that difference.

Supported banking classification accuracy was 85.65%, 85.10% and 85.05% for frozen, fine-tuned and reconstruction training, respectively. On CLINC150 it was 95.27%, 95.24% and 95.27%. Thus the large drop in related banking FAR occurred with little movement in closed-set accuracy. For the banking reconstruction model with centroid rejection, 94.65% of supported requests passed, and 87.53% of those accepted were assigned the correct service. A gate that keeps most customers can still route some of them incorrectly.

### 5.2  Did reconstruction help across seeds?

**Table 3. Change in related banking FAR after adding reconstruction, in percentage points.** Each comparison pairs decisions on the same 1,080 requests. Negative values favor reconstruction. Means use unrounded counts.

| Training setup | Gate | Seed 42 | Seed 43 | Seed 44 | Mean change |
| --- | --- | ---: | ---: | ---: | ---: |
| Kaggle | Centroid | −1.20 | −2.59 | −1.94 | −1.91 |
| Kaggle | Confidence | +1.02 | +0.56 | +0.93 | +0.83 |
| Local | Centroid | +0.19 | +0.46 | −0.28 | +0.12 |
| Local | Confidence | +0.65 | −0.46 | −0.56 | −0.12 |

Across the Kaggle seeds, mean centroid FAR fell from 45.74% to 43.83%. For confidence, it rose from 50.40% to 51.24%. At seed 42, reconstruction fixed 20 centroid false acceptances and introduced seven. With confidence it fixed 12 and introduced 23. The smaller net changes conceal different individual decisions. The Kaggle seed-42 row reproduces the initial banking comparison and is counted once within the three-seed mean. All seeds use the same test requests, so combining them as 3,240 independent observations would overstate the evidence.

The local repetitions did not preserve the Kaggle pattern. With the centroid rule, local reconstruction introduced two more false acceptances than it fixed at seed 42, five more at seed 43, and fixed three more than it introduced at seed 44. The runs establish sensitivity to the training setup. They do not isolate its cause. A fixed seed does not identify which software, numerical or data-loading difference mattered.

### 5.3  What did the detector get wrong?

“I can't verify my identity” received a centroid similarity of 0.957 against a cutoff of 0.612, and the classifier chose the service that explains why verification is required. The topic was correct while the action was wrong. This example came from high-scoring false acceptances. It illustrates a failure mode without estimating how frequently that explanation applies to other errors. In the same setting, the model accepted 455 of 1,080 related requests and only 23 of 1,000 unrelated requests. The difference explains why a broad OOS test alone gives an incomplete picture.

<!-- page -->

### 5.4  Alternative matching and limitations

A separate banking experiment matched requests to descriptions of the 50 supported services. A frozen encoder scored each request and description by cosine similarity. A jointly encoded pair model learned from one matching description, two hard negatives and one random negative per supported training request. Each method calibrated its maximum score on supported validation requests. Supported test acceptance was 93.80% for frozen matching and 94.55% for joint matching. Related FAR was 77.04% for frozen matching and 83.98% for joint matching. Both exceeded the initial reconstruction–centroid result of 42.13%. These are single-run comparisons of complete systems. The descriptions, supervision and prediction rule all changed, so the difference cannot be assigned to any one component.

The benchmark itself adds uncertainty. An exact-text audit after lowercasing and trimming compared banking training labels with labels for the same requests in the original BANKING77 splits. Of 5,905 training rows, 5,537 agreed, 366 disagreed and two had no exact match. The main results use the published BANKING77-OOS labels. One local sensitivity run corrected uniquely matched disagreements within the supported set and removed rows whose reference label lay outside it, leaving 5,760 examples. Related centroid FAR was 45.46% with standard fine-tuning and 45.65% with reconstruction. The additional run supports caution about a small reconstruction effect. It supplies no independent ground truth for the disputed labels.

The threshold also determines what an apparent improvement means. For related banking OOS at seed 42, standard and reconstruction centroid models had AUROC 0.8736 and 0.8746. Their OOS average precision was 0.7952 and 0.7940. The latter moved slightly downward even though FAR improved at the selected operating point. These metrics examine the whole score ranking, whereas FAR asks how many unsupported requests get through one particular gate. Deployment costs or a different supported acceptance target could change the preferred operating point.

## 6  Conclusion

Fine-tuning MiniLM substantially reduced false routing of held-out banking services in the initial experiment. Reconstruction provided a smaller gain when Kaggle models used centroid rejection, and its effect changed with the scoring rule and training setup. Even the Kaggle reconstruction–centroid runs accepted about 44 of every 100 related unsupported requests on average. A useful next experiment would group errors by the *action* the user requested and compare score distributions for closely related supported and held-out services. Repeating that analysis across acceptance targets would show where additional rejection starts to cost supported customers access to the correct service.

<!-- page -->

## References

[1] Larson, S., et al. (2019). An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction. EMNLP-IJCNLP. [Paper](https://aclanthology.org/D19-1131/)

[2] Casanueva, I., et al. (2020). Efficient Intent Detection with Dual Sentence Encoders. NLP for Conversational AI. [Paper](https://aclanthology.org/2020.nlp4convai-1.5/)

[3] Zhang, J., et al. (2022). Are Pre-trained Transformers Robust in Intent Classification? A Missing Ingredient in Evaluation of Out-of-Scope Intent Detection. NLP for Conversational AI. [Paper](https://aclanthology.org/2022.nlp4convai-1.2/)

[4] Reimers, N., and Gurevych, I. (2019). Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP. [Paper](https://aclanthology.org/D19-1410/)

[5] Wang, W., et al. (2020). MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers. NeurIPS. [Paper](https://arxiv.org/abs/2002.10957)

[6] Hendrycks, D., and Gimpel, K. (2017). A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks. ICLR. [Paper](https://arxiv.org/abs/1610.02136)

[7] Lee, K., et al. (2018). A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks. NeurIPS. [Paper](https://papers.neurips.cc/paper_files/paper/2018/hash/abdeb6f575ac5c6676b747bca8d09cc2-Abstract.html)

[8] Zhang, H., Xu, H., and Lin, T.-E. (2021). Deep Open Intent Classification with Adaptive Decision Boundary. AAAI. [Paper](https://arxiv.org/abs/2012.10209)

[9] Zhang, T., et al. (2024). A new approach for fine-tuning sentence transformers for intent classification and out-of-scope detection tasks. EMNLP Industry Track. [Paper](https://aclanthology.org/2024.emnlp-industry.68/)

[10] Zhang, J., et al. (2020). Discriminative Nearest Neighbor Few-Shot Intent Detection by Transferring Natural Language Inference. EMNLP. [Paper](https://aclanthology.org/2020.emnlp-main.411/)

[11] Sentence Transformers. all-MiniLM-L6-v2 model card. [Checkpoint](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

