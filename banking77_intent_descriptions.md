# BANKING77-OOS intent descriptions for review

These 50 draft sentences use the published supported intent labels and training examples. The notebook embeds the same text in its **Review the service descriptions** cell. Make edits in that cell, then set `DESCRIPTIONS_REVIEWED = True` there before training. Review against supported training examples only. The notebook preserves the released labels, including apparent text–label mismatches and the punctuation in `reverted_card_payment?`.

| Supported intent | Candidate service description |
|---|---|
| `Refund_not_showing_up` | Trace a refund that a customer already requested but has yet to receive. |
| `activate_my_card` | Help a customer activate a newly received card for use. |
| `apple_pay_or_google_pay` | Explain how to use Apple Pay or Google Pay with the account or to add funds. |
| `automatic_top_up` | Explain how to set up, schedule or manage automatic top-ups. |
| `balance_not_updated_after_bank_transfer` | Trace an incoming bank transfer that has yet to appear in the account balance. |
| `balance_not_updated_after_cheque_or_cash_deposit` | Investigate a cash or cheque deposit missing from the account balance. |
| `beneficiary_not_allowed` | Explain why a particular beneficiary is ineligible to receive a transfer. |
| `cancel_transfer` | Help a customer cancel or reverse a transfer they initiated. |
| `card_about_to_expire` | Explain what happens when a card approaches its expiry date and how renewal works. |
| `card_arrival` | Help track delivery of a card the customer has already ordered. |
| `card_linking` | Help link an existing card to the customer's account in the app. |
| `card_payment_fee_charged` | Explain a fee charged for making a card payment. |
| `card_payment_not_recognised` | Investigate a card payment the customer does not recognize. |
| `card_payment_wrong_exchange_rate` | Investigate the exchange rate applied to a card purchase in another currency. |
| `cash_withdrawal_charge` | Explain fees charged for withdrawing cash at an ATM. |
| `cash_withdrawal_not_recognised` | Investigate an ATM withdrawal the customer does not recognize. |
| `change_pin` | Explain how and where a customer can change their card PIN. |
| `country_support` | Explain in which countries the banking service is available. |
| `declined_card_payment` | Help with a card purchase that the merchant or payment system declined. |
| `declined_cash_withdrawal` | Help with an attempted ATM withdrawal that was declined. |
| `declined_transfer` | Investigate a money transfer that was explicitly declined. |
| `direct_debit_payment_not_recognised` | Investigate a direct debit that the customer does not recognize. |
| `disposable_card_limits` | Explain limits on the number or use of disposable virtual cards. |
| `edit_personal_details` | Help update personal account information such as a home address. |
| `exchange_charge` | Explain fees for exchanging one currency for another. |
| `exchange_via_app` | Explain how to convert money between currencies inside the app. |
| `extra_charge_on_statement` | Investigate an extra charge on a statement, such as a small pending amount. |
| `failed_transfer` | Troubleshoot a money transfer that could not be completed. |
| `fiat_currency_support` | Identify which fiat currencies customers can hold or exchange. |
| `getting_spare_card` | Explain how to obtain an additional card and any associated cost. |
| `lost_or_stolen_phone` | Help secure or access an account after the customer's phone is lost or stolen. |
| `order_physical_card` | Explain how to order a physical payment card. |
| `pending_card_payment` | Explain why a card purchase is still pending and when it may clear. |
| `pending_cash_withdrawal` | Investigate a cash withdrawal that still shows as pending. |
| `pending_top_up` | Help with a top-up that is still pending. |
| `pending_transfer` | Explain why a transfer is marked pending and when it may complete. |
| `request_refund` | Help initiate a request for a refund on a purchase. |
| `reverted_card_payment?` | Explain why a card purchase was reversed and the money returned. |
| `supported_cards_and_currencies` | Identify which payment cards or currencies can be used to top up an account. |
| `top_up_failed` | Troubleshoot an unsuccessful attempt to add money to an account. |
| `top_up_reverted` | Investigate a top-up that was credited and subsequently reversed. |
| `transaction_charged_twice` | Investigate a duplicate charge for a single transaction. |
| `transfer_fee_charged` | Explain a fee applied to a money transfer. |
| `transfer_not_received_by_recipient` | Trace an outgoing transfer that the intended recipient has yet to receive. |
| `transfer_timing` | Estimate how long it normally takes for a money transfer to arrive. |
| `verify_top_up` | Explain the steps for verifying a card used to top up the account. |
| `visa_or_mastercard` | Explain which card network will be issued and whether the customer can choose. |
| `why_verify_identity` | Explain why the bank requires a customer to verify their identity. |
| `wrong_amount_of_cash_received` | Investigate an ATM that dispensed a different amount of cash than expected. |
| `wrong_exchange_rate_for_cash_withdrawal` | Investigate an incorrect currency conversion rate applied to an ATM withdrawal. |
