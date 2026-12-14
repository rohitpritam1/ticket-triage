# Queue mapping

BANKING77 labels 77 intents. A support desk routes to teams, so the 77 intents were grouped into 9 queues by hand, from the intent names, before any model output was seen. The source of truth is `queue_mapping.json`, which the code loads and the tests check. It is version v2 (see "Change log" at the end). The original v1 is kept as `queue_mapping_v1_2026-12-13.json`.

Rules used: group by who would handle the ticket, not by topic words. Where an intent could go to two teams, it went where the customer's first need points. Examples of judgement calls: `declined_transfer` goes to transfers (not card usage), `transfer_fee_charged` to fx_and_fees (a fee question), `card_payment_not_recognised` to security_fraud (the first step is a fraud check), `reverted_card_payment?` to disputes_refunds, `disposable_card_limits` to product_info.

Queue descriptions in prose (these are what the zero-shot LLM sees) are in the JSON file.

## card_orders_delivery (10 intents)

Ordering, delivery and activation of cards: physical, spare, virtual and disposable cards, where a card is, when it will arrive, activating it, linking an existing card, replacing an expiring card.

`card_arrival`, `card_delivery_estimate`, `get_physical_card`, `order_physical_card`, `getting_spare_card`, `activate_my_card`, `card_about_to_expire`, `card_linking`, `getting_virtual_card`, `get_disposable_virtual_card`

## card_usage_issues (8 intents)

A card or payment that does not work as expected: card or contactless not working, payments or cash withdrawals declined or pending, wrong cash amount from an ATM. (The prose description sent to the LLM still ends with "Apple Pay or Google Pay problems", see the change log.)

`card_not_working`, `virtual_card_not_working`, `contactless_not_working`, `declined_card_payment`, `declined_cash_withdrawal`, `pending_card_payment`, `pending_cash_withdrawal`, `wrong_amount_of_cash_received`

## security_fraud (10 intents)

Security and fraud: lost or stolen card or phone, compromised card, card swallowed by an ATM, PIN blocked or changed, forgotten passcode, and card payments, direct debits or cash withdrawals the customer does not recognise.

`lost_or_stolen_card`, `lost_or_stolen_phone`, `compromised_card`, `card_swallowed`, `pin_blocked`, `change_pin`, `card_payment_not_recognised`, `direct_debit_payment_not_recognised`, `cash_withdrawal_not_recognised`, `passcode_forgotten`

## top_ups (13 intents)

Adding money to the account: top up by card, bank transfer, cash or cheque, auto top up, top up limits, and top ups that are pending, failed, reverted, charged a fee or not showing in the balance.

`automatic_top_up`, `top_up_by_bank_transfer_charge`, `pending_top_up`, `top_up_limits`, `top_up_reverted`, `balance_not_updated_after_cheque_or_cash_deposit`, `topping_up_by_card`, `verify_top_up`, `top_up_by_cash_or_cheque`, `top_up_failed`, `balance_not_updated_after_bank_transfer`, `top_up_by_card_charge`, `apple_pay_or_google_pay`

## transfers (9 intents)

Sending and receiving bank transfers: transfers that are pending, delayed, failed, declined, not received by the recipient, need cancelling, or a beneficiary that is not allowed, and how to receive money or transfer into the account.

`cancel_transfer`, `transfer_not_received_by_recipient`, `declined_transfer`, `pending_transfer`, `transfer_timing`, `beneficiary_not_allowed`, `failed_transfer`, `transfer_into_account`, `receiving_money`

## fx_and_fees (9 intents)

Exchange rates, currency exchange and fees: exchange rate questions, wrong exchange rate on a card payment or cash withdrawal, exchanging in the app, exchange charges, and unexpected charges or fees on card payments, cash withdrawals, transfers or the statement.

`exchange_rate`, `card_payment_wrong_exchange_rate`, `wrong_exchange_rate_for_cash_withdrawal`, `exchange_via_app`, `exchange_charge`, `extra_charge_on_statement`, `card_payment_fee_charged`, `cash_withdrawal_charge`, `transfer_fee_charged`

## disputes_refunds (4 intents)

Refunds and disputes: asking for a refund, a refund that has not shown up, being charged twice for one payment, and card payments that were reverted.

`request_refund`, `Refund_not_showing_up`, `transaction_charged_twice`, `reverted_card_payment?`

## identity_and_account (6 intents)

Identity checks and account administration: why and how to verify identity, failed verification, proving the source of funds, changing personal details, closing the account.

`why_verify_identity`, `unable_to_verify_identity`, `verify_my_identity`, `verify_source_of_funds`, `edit_personal_details`, `terminate_account`

## product_info (8 intents)

General product questions before or outside any problem: age limits, which countries, cards and currencies are supported, Visa or Mastercard, where the card is accepted, ATM support, limits on disposable cards.

`age_limit`, `country_support`, `supported_cards_and_currencies`, `fiat_currency_support`, `visa_or_mastercard`, `card_acceptance`, `atm_support`, `disposable_card_limits`

## Change log

- **2026-12-13 (v1):** written from the intent names alone, before any model output was seen. `apple_pay_or_google_pay` went to `card_usage_issues`.
- **2026-12-14 (v2):** `apple_pay_or_google_pay` moved to `top_ups`. Reason: an error audit of the zero-shot LLM found that this intent caused 6 of its 33 errors. The training data (not the test data) was then read: 111 of the 126 training messages for this intent are about topping up with Apple Pay or Google Pay ("How can I top up with Apple Pay?", "My Google pay top up isn't working"). The intent name hid that. v1 was a labelling mistake, not a model error. The same check on the other intents was not done, so other boundary cases may remain (for example `balance_not_updated_after_bank_transfer`, which a reasonable desk could send to either `top_ups` or `transfers`; it is left as it was).
- The queue descriptions in the JSON file (which the zero-shot LLM reads) were NOT edited in v2, so the cached LLM answers stay valid and the Sonnet run was not repeated (cost). The card_usage_issues description still mentions Apple Pay and Google Pay, so the LLM was nudged towards the old label. The re-scored LLM numbers are therefore, if anything, slightly low for the LLM.
- The Haiku few-shot prompt draws examples per queue from the training set, so its prompt changes with the mapping. It was re-run under v2 (new results file). Its v1 run is kept in `results/`.
- The keyword rules (`triage/rules.py`) were not edited and still send "apple pay" and "google pay" to `card_usage_issues`.
- Every system is re-scored against v2. Results files from 2026-12-13 are untouched. They carry v1 scores, and the summary built from them is superseded by the v2 summary.
