----------------------------- MODULE SparkBatch -----------------------------
EXTENDS Naturals, FiniteSets
CONSTANTS Requests, Limit, BypassLimit, LeakPermit
VARIABLE admitted, queued, running, answered, connected
vars == <<admitted, queued, running, answered, connected>>
Init == /\ admitted = {} /\ queued = {} /\ running = {} /\ answered = {} /\ connected = Requests
Admit(r) == /\ r \in (connected \ (admitted \cup answered)) /\ (Cardinality(admitted) < Limit \/ BypassLimit)
            /\ admitted' = admitted \cup {r} /\ queued' = queued \cup {r}
            /\ UNCHANGED <<running, answered, connected>>
Start == /\ running = {} /\ queued # {} /\ running' = queued /\ queued' = {}
         /\ UNCHANGED <<admitted, answered, connected>>
Finish == /\ running # {} /\ admitted' = IF LeakPermit THEN admitted ELSE admitted \ running
          /\ answered' = answered \cup (running \cap connected) /\ running' = {}
          /\ UNCHANGED <<queued, connected>>
Disconnect(r) == /\ r \in connected /\ connected' = connected \ {r}
                 /\ UNCHANGED <<admitted, queued, running, answered>>
Done == /\ queued = {} /\ running = {} /\ connected \subseteq answered /\ UNCHANGED vars
Next == (\E r \in Requests: Admit(r) \/ Disconnect(r)) \/ Start \/ Finish \/ Done
Spec == Init /\ [][Next]_vars /\ WF_vars(Start) /\ WF_vars(Finish)
Capacity == Cardinality(admitted) <= Limit
Ownership == /\ queued \subseteq admitted /\ running \subseteq admitted /\ queued \cap running = {}
Completion == \A r \in Requests: (r \in admitted) ~> (r \notin admitted)
=============================================================================
