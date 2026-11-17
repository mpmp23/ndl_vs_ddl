"""Draft full-corpus interface signatures. No law bodies or benchmark answers."""
from symbolic_tools.query import Registry, Symbol

TYPES=frozenset({'Supplier','Consumer','Complaint','Event','Staff','Issue','Bill','Error','Amount','Action'})

def sym(name, args, description, minimum=None):
    return Symbol(name,tuple(tuple(a) if isinstance(a,(tuple,list)) else (a,) for a in args),description,minimum)

# Situation properties are explicit. In particular, Now predicates are not historical.
PROPERTIES = (
 sym('Case',['Supplier','Consumer','Complaint'],'Supplier responsible for this consumer complaint'),
 sym('Urgent',['Complaint'],'Complaint is urgent'),
 sym('FirstContactResolutionPossible',['Complaint'],'Resolution is possible on first contact'),
 sym('IndividualCircumstancesAdvised',['Complaint'],'Relevant individual circumstances were advised to supplier'),
 sym('IndicatesIssue',['Complaint','Issue'],'Complaints indicate this wider issue'),
 sym('CurrentBillError',['Complaint','Bill','Error'],'Error on a current bill associated with this complaint'),
 sym('DisputedAmount',['Complaint','Amount'],'Specified amount disputed in this complaint'),
 sym('UnresolvedNow',['Complaint'],'Complaint currently unresolved to consumer satisfaction'),
 sym('SupplierAwareUnresolvedNow',['Complaint'],'Supplier currently aware complaint unresolved to consumer satisfaction'),
 sym('EligibleInvestigationNow',['Complaint'],'Supplier, TIO, or recognised third party currently investigating'),
 sym('InternalHandlingNow',['Complaint'],'Complaint is currently handled internally'),
 sym('WithinSevenWorkingDaysNow',['Event'],'Evaluation time is within the seven-working-day hold following this notification'),
 sym('DoesNotBelieveTimelyResolution',['Complaint'],'Supplier does not believe applicable ordinary/urgent resolution period can be met'),
 sym('FurtherDelayAtLeastTen',['Complaint'],'Anticipated delay is at least ten working days beyond applicable initial period'),
 sym('MassServiceDisruption',['Complaint'],'Anticipated delay is caused by a declared mass service disruption'),
 sym('DelayToPromisedTimeframe',['Complaint'],'A promised resolution timeframe is or will be missed'),
 sym('AlternativeTimeframeAgreed',['Complaint'],'Consumer and supplier agreed an alternative delivery timeframe'),
 sym('NecessaryConsumerActionIncomplete',['Complaint'],'Required implementation depends on incomplete consumer actions'),
 sym('ClosureConsent',['Complaint'],'Consumer has consented to the closure under discussion'),
 sym('CompliedC',['Complaint'],'Clause 8.2.1(c) has been complied with for this closure'),
 sym('CompliedD',['Complaint'],'Clause 8.2.1(d) has been complied with for this closure; source not in supplied corpus'),
 sym('CompliedE',['Complaint'],'Clause 8.2.1(e) has been complied with for this closure; source not in supplied corpus'),
 sym('WrittenConfirmationRequestedAtClosure',['Complaint'],'Consumer requested written confirmation at closure'),
 sym('DissatisfiedAfterPrioritisationAndEscalation',['Complaint'],'Consumer remains dissatisfied after both internal processes completed'),
 sym('RelevantStaff',['Supplier','Staff'],'Member of staff is relevant to complaint handling'),
)
CHANNELS=tuple(sym(n,['Event'],d) for n,d in [
 ('Email','Email complaint receipt'),('EndorsedWeb','Complaint receipt through endorsed website'),
 ('Post','Postal complaint receipt'),('RecordedTelephone','Telephone message receipt without staff contact'),
 ('DirectTelephone','Direct telephone conversation receipt'),('InPerson','In-person complaint receipt')])
# DDL event relations retain their explicit event anchor while remaining compact.
EVENTS={
 'Received':('Receipt','Supplier'),
 'FirstContact':('FirstContactEvent','Consumer'),
 'RemedyOffered':('RemedyOffer','Supplier'),
 'ResolutionAccepted':('AcceptResolution','Consumer'),
 'InvestigationCompleted':('CompleteInvestigation','Supplier'),
 'OutcomeNotified':('NotifyOutcome','Supplier'),
 'ClosedWithConsent':('CloseWithConsent','Supplier'),
 'TimeframeDissatisfactionTold':('TellTimeframeDissatisfaction','Consumer'),
 'UrgentTreatmentRequested':('RequestUrgentTreatment','Consumer'),
 'ProgressDissatisfactionTold':('TellProgressDissatisfaction','Consumer'),
 'ResolutionDissatisfactionTold':('TellResolutionDissatisfaction','Consumer'),
 'FurtherOptionsAsked':('AskFurtherOptions','Consumer'),
}
EVENT_FACTS=tuple(sym(n,['Supplier','Consumer','Complaint','Event'],f'{event} involving supplier, consumer, complaint, and event anchor') for n,(event,_) in EVENTS.items())
ROLES=(sym('Agent',['Event',('Supplier','Consumer','Staff')],'Actor performing this event'),
       sym('SupplierParty',['Event','Supplier'],'Responsible supplier involved in this event'),
       sym('ConsumerParty',['Event','Consumer'],'Consumer involved in this event'),
       sym('AboutComplaint',['Event','Complaint'],'Complaint concerned by event'),
       sym('Recipient',['Event','Consumer'],'Consumer receiving this action'),
       sym('IssueTheme',['Event','Issue'],'Wider issue addressed by action'),
       sym('BillTheme',['Event','Bill'],'Bill addressed by action'),
       sym('ErrorTheme',['Event','Error'],'Billing error addressed by action'),
       sym('AmountTheme',['Event','Amount'],'Specified disputed amount concerned'),
       sym('StaffTheme',['Event','Staff'],'Relevant staff member concerned'),
       sym('ActionTheme',['Event','Action'],'Necessary implementation action concerned'))
KINDS=['Acknowledge','SeekResolution','ImplementUrgentProcess','EnsureRemedyAwareness',
 'TailorRootCause','TailorCircumstances','AddressIssueRootCause','ResolveBillingError',
 'CreditManagement','LegalProceedings','AdviseProposedResolution','ConfirmUrgentResolution',
 'ImplementUrgentResolution','AdviseDelayReasons','AdviseCompletionTimeframe','AdviseExternalOptions',
 'AdvisePromisedDelay','ProvideMonitoring','AdviseResolution','CompleteAction','CloseComplaint',
 'SendWrittenConfirmation','AdviseInternalPrioritisation','AdviseInternalEscalation']
MODIFIERS=(sym('WithinWorkingDays',['Event','Event','Integer'],'Action within inclusive nonnegative working-day difference from anchor',0),
 sym('BeforeWorkingDay',['Event','Event','Integer'],'Action at nonnegative working-day difference strictly less than bound',0),
 sym('Immediate',['Event','Event'],'Immediate action relative to anchor'),
 sym('AsSoonAsPracticable',['Event','Event'],'As soon as practicable following anchor'),
 sym('OnFirstContact',['Event','Event'],'Action during the identified first contact'),
 sym('EverydayLanguage',['Event'],'Action uses everyday language'),
 sym('IncludingTIO',['Event'],'External-options advice includes the TIO'),
 sym('NecessaryFor',['Action','Complaint'],'Implementation action necessary to deliver accepted complaint resolution'))

# Compact DDL actions: modifier variants are explicit vocabulary, not inferred from names.
DDL_ACTION_SPECS={
 'AcknowledgeWithin':('Supplier Consumer Complaint Event Integer','Acknowledge within working days after receipt'),
 'AcknowledgeImmediately':('Supplier Consumer Complaint Event','Acknowledge immediately after receipt'),
 'SeekResolutionFirstContact':('Supplier Consumer Complaint Event','Seek resolution during first contact'),
 'ImplementUrgentProcess':('Supplier','Implement process identifying and managing urgent complaints'),
 'EnsureRemedyAwareness':('Supplier Staff','Ensure relevant staff aware of available remedies'),
 'TailorRootCause':('Supplier Consumer Complaint','Tailor offered remedy to complaint root cause'),
 'TailorCircumstances':('Supplier Consumer Complaint','Tailor offered remedy to advised individual circumstances'),
 'AddressIssueRootCause':('Supplier Issue','Address root cause of wider issue'),
 'ResolveBillingError':('Supplier Consumer Complaint Bill Error','Resolve current-bill error'),
 'CreditManagement':('Supplier Consumer Complaint Amount','Take credit management action concerning disputed amount now'),
 'LegalProceedings':('Supplier Consumer Complaint','Commence legal proceedings concerning complaint now'),
 'AdviseProposedResolutionWithin':('Supplier Consumer Complaint Event Integer','Advise proposed resolution within working days after receipt'),
 'ConfirmUrgentResolution':('Supplier Consumer Complaint','Confirm proposed resolution of urgent aspects'),
 'ImplementUrgentResolutionWithin':('Supplier Consumer Complaint Event Integer','Implement accepted urgent aspects within working days after receipt'),
 'AdviseDelayReasonsBefore':('Supplier Consumer Complaint Event Integer','Advise reasons before given working day after receipt'),
 'AdviseCompletionTimeframeBefore':('Supplier Consumer Complaint Event Integer','Advise specific completion timeframe before given working day'),
 'AdviseExternalOptionsBefore':('Supplier Consumer Complaint Event Integer','Advise external options including TIO before given working day'),
 'AdviseExternalOptions':('Supplier Consumer Complaint','Advise external options including TIO'),
 'AdvisePromisedDelay':('Supplier Consumer Complaint','Advise delay to promised timeframe'),
 'ProvideMonitoring':('Supplier Consumer Complaint','Provide means to monitor complaint progress'),
 'AdviseResolutionEverydayPracticable':('Supplier Consumer Complaint Event','Advise resolution in everyday language as soon as practicable after investigation'),
 'AdviseResolutionEveryday':('Supplier Consumer Complaint','Advise resolution in everyday language'),
 'CompleteAllNecessaryWithin':('Supplier Consumer Complaint Event Integer','Complete ALL necessary actions within working days after acceptance'),
 'CloseComplaint':('Supplier Consumer Complaint','Close complaint under current consent and exception circumstances'),
 'SendWrittenConfirmationWithin':('Supplier Consumer Complaint Event Integer','Send written resolution confirmation within working days of coincident request and closure'),
 'AdviseInternalPrioritisation':('Supplier Consumer Complaint','Advise about internal prioritisation process'),
 'AdviseInternalEscalation':('Supplier Consumer Complaint','Advise about internal escalation process'),
}
DDL_ACTIONS=tuple(sym(n,signature.split(),description,0 if 'Integer' in signature else None)
                  for n,(signature,description) in DDL_ACTION_SPECS.items())
NEOD_ACTIONS=tuple(sym(n,['Event'],n+' action') for n in KINDS)+ROLES+MODIFIERS
NEOD_EVENTS=tuple(sym(n,['Event'],n+' occurrence; Agent is the '+actor+' performing this event. Receipt Agent is the receiving supplier, not the sending consumer.' if n=='Receipt' else n+' occurrence; Agent is the '+actor+' performing this event.') for n,actor in EVENTS.values())
REGISTRIES={
 'DDL':Registry('tcpc-ddl-v2',TYPES,PROPERTIES+CHANNELS+EVENT_FACTS+DDL_ACTIONS,DDL_ACTIONS,False),
 'NEOD':Registry('tcpc-neod-v2',TYPES,PROPERTIES+CHANNELS+NEOD_EVENTS+NEOD_ACTIONS,NEOD_ACTIONS,True),
}
