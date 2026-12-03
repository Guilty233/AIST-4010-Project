# Recognizing unsupported requests in intent classification

Recording script for the ten-slide v3 deck. Target finish 5:50. Timings are rehearsal cues.

## 1. My question to HARO · 0:00–0:20

I wanted to stop a recurring Adobe charge, but I couldn’t log in to cancel the subscription. So I asked Hang Seng’s chatbot, HARO, what I could do. Its reply explained what would happen if I paid late. I still didn’t know how to stop the next charge.

## 2. Why this matters · 0:20–0:50

When I asked again, HARO asked me to rephrase. I couldn’t tell whether it supported cancellation. Both messages concerned a charge, but paying a charge and stopping future charges require different actions. When should an assistant route a request to one of its services, and when should it say it can’t help?

I investigate whether reconstruction helps MiniLM reject unsupported requests when the assistant must still accept about 95% of supported validation requests. Across three Kaggle runs, reconstruction helped when rejection used centroid similarity and hurt when it used classifier confidence. Local repetitions produced smaller, mixed changes.
## 3. What counts as success? · 0:50–1:20

I measure false acceptance rate, or FAR. If forty out of a hundred unsupported requests get routed to existing services, FAR is forty percent. Rejecting everything would give a FAR of zero, but customers still need help. So I set the cutoff to accept about ninety-five percent of supported validation requests, then evaluate on separate test requests.

## 4. Why MiniLM, and what changes during training? · 1:20–1:57

My experiment focuses on the routing decision before a reply is written. MiniLM is a compact language encoder: it turns a request into a vector, and a classifier uses that vector to predict a service. Keeping the encoder family fixed lets me test what each training change contributes. First, I freeze MiniLM and train just the classifier. Next, I fine-tune both together. In the third version, I also train an autoencoder to reconstruct the request vector.

## 5. Two rejection rules · 1:57–2:42

Even for an unsupported request, the classifier can pick a service. I test two ways to decide whether to trust that choice. The confidence rule takes the highest probability the classifier assigns to any service. The centroid rule uses the training requests to calculate an average vector, or center, for each service. Its score is the cosine similarity to the closest center. For each model and rule, I set the cutoff using the lowest five percent of supported validation scores. If the new request reaches the cutoff, I accept the classifier’s predicted service. Otherwise, I reject it.

## 6. How I tested the detector · 2:42–3:10

I trained on supported requests only. CLINC150 covers many tasks. The banking dataset separates fifty supported services from twenty-seven held-out banking services. That lets me compare two kinds of unsupported requests: those about banking and those about unrelated topics. Across both datasets, I tested three training variants with two rejection rules.

## 7. What improved? · 3:10–3:58

Here I keep the centroid rule fixed and follow the same 1,080 unsupported banking requests through all three models. In the initial run, the frozen model accepted 647 of them by mistake. Fine-tuning brought that down to 468. Adding reconstruction brought it down to 455. So fine-tuning accounted for 179 fewer false acceptances, and reconstruction accounted for another thirteen. All three models still accepted roughly ninety-five percent of supported test requests. Acceptance and correct classification are separate outcomes: the final model assigned the correct service to about eighty-five percent of all supported banking test requests.

## 8. Why familiar requests still get through · 3:58–4:41

Take this real test request: “I can’t verify my identity.” The customer needs help completing verification. The model routed it to a service that explains why verification is required. Its similarity score was about zero point nine six, well above the cutoff of zero point six one. That was a false acceptance. In that run, the model accepted forty-two percent of unsupported banking requests, compared with just over two percent of unrelated requests. I also tried matching requests to written service descriptions. Both matching methods accepted more unsupported banking requests than the centroid approach.

## 9. Did the reconstruction gain repeat? · 4:41–5:26

Thirteen fewer errors in one run is a small difference, so I repeated the banking comparison with three random seeds on Kaggle. With the centroid rule, reconstruction lowered false acceptance in all three runs. The average fell from about forty-six to forty-four percent, a reduction of 1.91 percentage points. With the confidence rule, the direction reversed in every run: the average rose from 50.40 to 51.24 percent. Local repetitions gave mixed results, so the size and consistency of that gain also varied across setups.

## 10. Takeaway · 5:26–5:50

Going back to my question about the Adobe charge, the distinction was in what I wanted the bank to do. Fine-tuning helped the detector recognize that boundary. Even with reconstruction and the centroid rule, it still accepted about forty-four out of every hundred unsupported banking requests across the Kaggle runs. Those familiar-sounding requests are where this detector still needs work. Thank you.

