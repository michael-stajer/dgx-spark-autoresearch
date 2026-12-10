---- MODULE RoceMailbox ----
\* Two ranks reuse one payload mailbox. GPU consume can be delayed arbitrarily.
\* The fixed ready barrier waits for both prior GPU consumers before a write.
\* CQ batching and the separate alternating small mailboxes are tested in C.
EXTENDS Naturals
CONSTANTS Exchanges, UseReadyBarrier
Ranks == {0, 1}
VARIABLES pc, seq, ready, mailbox, badRead
vars == <<pc, seq, ready, mailbox, badRead>>
Init ==
  /\ pc = [r \in Ranks |-> "compute"]
  /\ seq = [r \in Ranks |-> 1]
  /\ ready = [r \in Ranks |-> 0]
  /\ mailbox = [r \in Ranks |-> 0]
  /\ badRead = FALSE
TypeOK ==
  /\ pc \in [Ranks -> {"compute", "barrier", "wait", "consume", "done"}]
  /\ seq \in [Ranks -> 1..Exchanges]
  /\ ready \in [Ranks -> 0..Exchanges]
  /\ mailbox \in [Ranks -> 0..Exchanges]
  /\ badRead \in BOOLEAN
Ready(r) ==
  /\ pc[r] = "compute"
  /\ ready' = [ready EXCEPT ![r] = seq[r]]
  /\ pc' = [pc EXCEPT ![r] = "barrier"]
  /\ UNCHANGED <<seq, mailbox, badRead>>
Send(r) ==
  /\ pc[r] = "barrier"
  /\ (~UseReadyBarrier \/ (\A p \in Ranks : ready[p] >= seq[r]))
  /\ mailbox' = [mailbox EXCEPT ![1-r] = seq[r]]
  /\ pc' = [pc EXCEPT ![r] = "wait"]
  /\ UNCHANGED <<seq, ready, badRead>>
Receive(r) ==
  /\ pc[r] = "wait"
  /\ mailbox[r] >= seq[r]
  /\ pc' = [pc EXCEPT ![r] = "consume"]
  /\ UNCHANGED <<seq, ready, mailbox, badRead>>
Consume(r) ==
  /\ pc[r] = "consume"
  /\ badRead' = (badRead \/ mailbox[r] # seq[r])
  /\ pc' = [pc EXCEPT ![r] = IF seq[r] = Exchanges THEN "done" ELSE "compute"]
  /\ seq' = [seq EXCEPT ![r] = IF @ = Exchanges THEN @ ELSE @ + 1]
  /\ UNCHANGED <<ready, mailbox>>
Step(r) == Ready(r) \/ Send(r) \/ Receive(r) \/ Consume(r)
Finished == (\A r \in Ranks : pc[r] = "done") /\ UNCHANGED vars
Next == (\E r \in Ranks : Step(r)) \/ Finished
Spec == Init /\ [][Next]_vars /\ (\A r \in Ranks : WF_vars(Step(r)))
NoBadRead == ~badRead
AllComplete == <> (\A r \in Ranks : pc[r] = "done")
====
