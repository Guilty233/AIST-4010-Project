# Recognizing Unsupported Requests in Intent Classification

Recording script for `Unsupported_Requests_6min_v4.pptx`. The timings are rehearsal cues for a 5:50 finish and allow for pauses on the results slides.

## 1. Project title · 0:00–0:18

Hi, I’m Liauw Tz Ming. My project is called “Recognizing Unsupported Requests in Intent Classification.” I wanted to see if a chatbot could tell when a customer asks for something it can’t help with.

## 2. My question to HARO · 0:18–1:00

The idea came from a question I asked Hang Seng’s chatbot, HARO. I couldn’t log in to Adobe to cancel a subscription, so I asked the bank how I could stop the next charge. HARO told me what would happen if I paid late.

I tried asking another way, and HARO asked me to rephrase again. I still didn’t know whether it could help. That made me wonder how a chatbot should decide when to send a request to one of its services and when to say it can’t help.

## 3. What counts as success? · 1:00–1:35

I count how often the model sends an unsupported request to an existing service by mistake. That’s the false acceptance rate. If it lets forty out of a hundred unsupported requests through, the rate is forty percent.

The model also needs to let supported requests through. I use a separate set of supported examples to pick a cutoff that lets about ninety-five percent through. Then I use that same cutoff on the test requests.

## 4. Three ways to train the model · 1:35–2:10

I use MiniLM to turn each request into a list of numbers that represents its meaning. A classifier uses those numbers to pick a service.

In the first version, I train only the classifier. In the second, I also train MiniLM on the task. That’s fine-tuning. In the third, I add a training exercise where the model tries to rebuild that list of numbers. I call that reconstruction. I wanted to see if this extra step helps the model spot unsupported requests.

## 5. Two ways to decide whether to accept a request · 2:10–2:50

The classifier always picks a service, so I need a way to decide whether to go with its pick. The first rule uses the probability the classifier gives its top choice.

For the second rule, I average the numbers MiniLM produces for the training examples of each service. That gives me a center for each service. Then I check how similar the new request is to the closest center. I call this the centroid rule. With either rule, a high enough score lets the classifier’s choice through. A lower score means the request is rejected.

## 6. How I tested it · 2:50–3:14

I tested on CLINC150, which covers a range of topics, and on a banking dataset. The banking dataset holds some services out of training. At test time, I compare requests for those held-out services with requests about unrelated topics. That lets me see what happens when an unsupported request still sounds like banking.

## 7. Fine-tuning made the biggest difference · 3:14–3:58

This chart shows one run using the centroid rule. Look at the first two bars. The model went from wrongly accepting about sixty percent of unsupported banking requests to about forty-three percent after fine-tuning. Adding reconstruction brought it down to about forty-two percent.

Most of the improvement came from fine-tuning. The extra step made a smaller difference. All three versions still let about ninety-five percent of supported test requests through.

## 8. Why banking requests still get through · 3:58–4:39

Here’s one request from the test set. “I can’t verify my identity.” The customer needs help getting through verification. The model sends them to a service that explains why verification is required. It recognized the topic and picked the wrong action.

In that same run, the model let about forty-two percent of unsupported banking requests through. For unrelated requests, it was about two percent. A test with only unrelated requests would miss that problem.

## 9. Did reconstruction help again? · 4:39–5:28

I compared the fine-tuned models with and without reconstruction across three Kaggle runs, including the one I just showed. With the centroid rule, reconstruction lowered false acceptance each time. On average, the rate went from about forty-six to forty-four percent. With the confidence rule, adding reconstruction let slightly more unsupported requests through in all three runs. When I repeated the experiment locally, the results were mixed. So the small gain depended on both the rule and the training setup.

## 10. Takeaway · 5:28–5:50

Back to my Adobe charge, the chatbot picked up on the topic and missed what I wanted to do. Fine-tuning helped in the benchmark. Even with reconstruction and the centroid rule, about forty-four out of a hundred unsupported banking requests still got through. That’s the part I’d focus on improving next. Thank you.
