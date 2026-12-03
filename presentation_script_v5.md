# Recognizing Unsupported Requests in Intent Classification

## 1. Project title

Hi, I’m Liauw Tz Ming. My project title is “Recognizing Unsupported Requests in Intent Classification.” In this project, I wanted to see if a chatbot could tell when a customer asks for a service it doesn’t support.

## 2. My first question to HARO

The idea came from a conversation with Hang Seng’s chatbot, HARO. At that time, I couldn’t log in to Adobe to cancel my subscription, so I asked the bank how to stop the next charge. but HARO just answer me about late fees, which didn’t answer my question at all.

## 3. What happened when I asked again 

So, I tried again and asked more directly about stopping a recurring card charge. This time, HARO asked me to rephrase it . I still didn’t know whether it offered that service in HARO. But that made me wonder how a chatbot could tell when it has a service that can help and when it should say it can’t.

## 4. What counts as success? 

So this question bring me a concern about how to reduce the number of unsupported requests the model accepts by mistake, while still accepting most supported requests.

False acceptance rate, or FAR, is the number of unsupported requests the model accepts by mistake, divided by the total number of unsupported requests tested.

I choose a cutoff that accepts about ninety-five percent of supported validation requests. Then I use the same cutoff on the test set.
## 5. Three ways to train MiniLM 

In this project, I chose MiniLM because it’s a compact model trained to compare sentences by meaning. That’s useful here because I can compare a customer’s request with examples of the services the chatbot supports. The rough idea of it is that it first turns each request into embedding. Then, the classifier uses that embedding to predict which supported service fits best.

I compare three ways to train the model. First, I keep MiniLM fixed and train the classifier. Then I fine-tune MiniLM and the classifier together. In the third version, I add an autoencoder that learns to rebuild the embedding during training. 

## 6. Two rules for accepting requests 

The classifier always picks a service, even for requests the chatbot can’t handle. So I compare two ways to decide whether to accept a request.

The confidence rule uses the probability of the classifier’s top prediction. For the centroid rule, I average the training embeddings for each service to get a center. I use cosine similarity to compare the new request with those centers, and take the highest similarity as the score.

I set a score threshold for each model and rule. If the score reaches it, I keep the classifier’s choice. Otherwise, I reject the request.

## 7. The harder test in banking 

In this project, I tested on two datasets. CLINC150 covers a range of topics and has a hundred and fifty supported intents. BANKING77-OOS has fifty supported banking intents and holds out twenty-seven others.

That gives me one thousand and eighty test requests for held-out banking services and another thousand about unrelated topics. This lets me compare two kinds of unsupported requests. On each dataset, I test all three training setups with both rejection rules.

## 8. Fine-tuning made the biggest difference 

The bars here show false acceptance on BANKING77-OOS, using the centroid rule in the initial run. They cover requests for the held-out banking services. The frozen model accepted about sixty percent by mistake. Fine-tuning brought that down to forty-three percent. Adding reconstruction took it to forty-two percent, or thirteen fewer false acceptances than fine-tuning alone.

All three models still accepted about ninety-five percent of supported banking test requests. That tells us how many passed the cutoff. Accuracy measures whether the classifier picked the right service. 

In the bottom row, the false acceptance rate in CLINC150 fell from about nineteen to eleven percent, the biggest drop also came from the fine-tuning.


## 9. Why familiar requests still get through 

Here's an example of what kind of request the model got wrong. “I can’t verify my identity.”  The model sent them to a service that explains why identity verification is required. Both are about identity verification, but the customer wanted help completing it. The service only explains why it’s required. 

In that same run, this model accepted about forty-two percent of unsupported requests that were about banking. For unrelated requests, it was only about two percent. Both groups are out of scope requests. The related requests ask for banking services left out of training. The unrelated requests are about other topics.

## 10. Did reconstruction help across runs?

I compared the models with and without reconstruction across three kaggle runs including the first run. With the centroid rule, reconstruction helped in all three. The average false acceptance rate fell from about forty-six to forty-four percent.

With the confidence rule, it went the other way in every run, from fifty point four to fifty-one point two percent on average. 

## 11. Takeaway 

Fine-tuning helped the model reject more unsupported requests. But even after training, it still accepted about forty-four in a hundred requests for banking services it couldn’t handle. That was the main limitation I found in this project. Thank you.