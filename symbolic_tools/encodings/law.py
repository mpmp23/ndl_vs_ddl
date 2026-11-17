"""Source-driven draft normative rules for all 22 frozen TCPC passages.

No benchmark IDs, expected labels, or natural-language query processing here.
This is trusted code: requests cannot add or replace rules.
"""
from itertools import product
from dataclasses import dataclass
from .vocabulary import EVENTS


def p(name,*args): return {'op':'pred','name':name,'args':list(args)}
def AND(*args): return {'op':'and','args':list(args)}
def OR(*args): return {'op':'or','args':list(args)}
def NOT(arg): return {'op':'not','arg':arg}
def exists(name,typ,arg): return {'op':'exists','vars':[{'id':name,'type':typ}],'arg':arg}


@dataclass(frozen=True)
class Norm:
    section: str
    condition: dict
    operator: str
    action: dict


def event(representation,kind,s,c,q,e):
    if representation=='DDL':return p(kind,s,c,q,e)
    event_kind,actor_type=EVENTS[kind]
    return AND(p(event_kind,e),p('SupplierParty',e,s),p('ConsumerParty',e,c),
               p('AboutComplaint',e,q),p('Agent',e,s if actor_type=='Supplier' else c))


def action(representation,name,*args):
    if representation=='DDL':return p(name,*args)
    # Each mapping is a fixed rendering of the source action, not a query repair.
    s=args[0]
    basic=[p('Agent','$e',s)]
    kind=name
    if name=='ImplementUrgentProcess':pass
    elif name=='EnsureRemedyAwareness':basic.append(p('StaffTheme','$e',args[1]))
    elif name=='AddressIssueRootCause':basic.append(p('IssueTheme','$e',args[1]))
    else:
        _,c,q,*rest=args
        basic.append(p('AboutComplaint','$e',q))
        if name not in {'CreditManagement','LegalProceedings','CloseComplaint'}:
            basic.append(p('Recipient','$e',c))
        if name in {'AcknowledgeWithin','AdviseProposedResolutionWithin','ImplementUrgentResolutionWithin','SendWrittenConfirmationWithin'}:
            kind=name.removesuffix('Within'); anchor,n=rest
            basic.append(p('WithinWorkingDays','$e',anchor,n))
        elif name=='AcknowledgeImmediately':
            kind='Acknowledge';basic.append(p('Immediate','$e',rest[0]))
        elif name=='SeekResolutionFirstContact':
            kind='SeekResolution';basic.append(p('OnFirstContact','$e',rest[0]))
        elif name.endswith('Before'):
            kind=name.removesuffix('Before');anchor,n=rest
            basic.append(p('BeforeWorkingDay','$e',anchor,n))
        elif name=='ResolveBillingError':
            basic.extend([p('BillTheme','$e',rest[0]),p('ErrorTheme','$e',rest[1])])
        elif name=='CreditManagement':basic.append(p('AmountTheme','$e',rest[0]))
        elif name in {'AdviseResolutionEverydayPracticable','AdviseResolutionEveryday'}:
            kind='AdviseResolution';basic.append(p('EverydayLanguage','$e'))
            if name.endswith('Practicable'):basic.append(p('AsSoonAsPracticable','$e',rest[0]))
        elif name=='CompleteAllNecessaryWithin':
            anchor,n=rest
            body=exists('$e','Event',AND(p('CompleteAction','$e'),*basic,
                           p('ActionTheme','$e','$a'),p('WithinWorkingDays','$e',anchor,n)))
            return {'op':'forall','vars':[{'id':'$a','type':'Action'}],
                    'arg':OR(NOT(p('NecessaryFor','$a',q)),body)}
        if kind=='AdviseExternalOptions':basic.append(p('IncludingTIO','$e'))
    return exists('$e','Event',AND(p(kind,'$e'),*basic))


def instantiate(representation,entities):
    """Finite named discourse instances; normative action quantifiers stay unbounded."""
    domains={t:[] for t in ['Supplier','Consumer','Complaint','Event','Staff','Issue','Bill','Error','Amount','Action']}
    for entity in entities:domains[entity['type']].append(entity['id'])
    norms=[]
    def add(section,condition,name,*args,operator='O'):
        norms.append(Norm('8.2.1.'+section,condition,operator,action(representation,name,*args)))
    # Supplier-wide duties, not conditional on a complaint being declared.
    for s in domains['Supplier']:
        # A zero-argument factual truth marker is not exposed; empty AND is internal True.
        add('a.iii',AND(),'ImplementUrgentProcess',s)
        for staff in domains['Staff']:
            add('a.iv.A',p('RelevantStaff',s,staff),'EnsureRemedyAwareness',s,staff)
    for s,c,q in product(domains['Supplier'],domains['Consumer'],domains['Complaint']):
        case=p('Case',s,c,q)
        def ev(kind,e):return event(representation,kind,s,c,q,e)
        def rule(section,condition,name,*tail,operator='O'):
            add(section,AND(case,condition),name,s,c,q,*tail,operator=operator)
        # Present-state restrictions are not persisted from historical events.
        for amount in domains['Amount']:
            rule('a.v',AND(p('DisputedAmount',q,amount),p('UnresolvedNow',q),
                          p('SupplierAwareUnresolvedNow',q),p('EligibleInvestigationNow',q)),
                 'CreditManagement',amount,operator='F')
        rule('a.vi',p('InternalHandlingNow',q),'LegalProceedings',operator='F')
        rule('a.viii',p('Urgent',q),'ConfirmUrgentResolution')
        rule('a.x',p('DelayToPromisedTimeframe',q),'AdvisePromisedDelay')
        rule('a.xi',AND(),'ProvideMonitoring')
        rule('a.xiv',AND(NOT(p('ClosureConsent',q)),NOT(p('CompliedC',q)),
                         NOT(p('CompliedD',q)),NOT(p('CompliedE',q))),
             'CloseComplaint',operator='F')
        rule('b',p('DissatisfiedAfterPrioritisationAndEscalation',q),'AdviseExternalOptions')
        for issue in domains['Issue']:
            add('a.iv.C',AND(case,p('IndicatesIssue',q,issue)),'AddressIssueRootCause',s,issue)
        for bill,error in product(domains['Bill'],domains['Error']):
            rule('a.iv.D',p('CurrentBillError',q,bill,error),'ResolveBillingError',bill,error)
        for e in domains['Event']:
            receipt=ev('Received',e)
            for channels,name,tail in [
                (['Email','EndorsedWeb','Post','RecordedTelephone'],'AcknowledgeWithin',(e,2)),
                (['DirectTelephone','InPerson'],'AcknowledgeImmediately',(e,))]:
                rule('a.i',AND(receipt,OR(*[p(channel,e) for channel in channels])),name,*tail)
            rule('a.ii',AND(ev('FirstContact',e),p('FirstContactResolutionPossible',q)),
                 'SeekResolutionFirstContact',e)
            rule('a.iv.B',ev('RemedyOffered',e),'TailorRootCause')
            rule('a.iv.B',AND(ev('RemedyOffered',e),p('IndividualCircumstancesAdvised',q)),'TailorCircumstances')
            rule('a.vi',AND(ev('OutcomeNotified',e),p('WithinSevenWorkingDaysNow',e)),
                 'LegalProceedings',operator='F')
            rule('a.vii',receipt,'AdviseProposedResolutionWithin',e,15)
            for acceptance in domains['Event']:
                rule('a.viii',AND(receipt,p('Urgent',q),ev('ResolutionAccepted',acceptance)),
                     'ImplementUrgentResolutionWithin',e,2)
            for urgent,n in [(False,15),(True,2)]:
                trigger=AND(receipt,p('Urgent',q) if urgent else NOT(p('Urgent',q)),
                            p('DoesNotBelieveTimelyResolution',q))
                rule('a.ix.A',trigger,'AdviseDelayReasonsBefore',e,n)
                rule('a.ix.B',trigger,'AdviseCompletionTimeframeBefore',e,n)
                rule('a.ix.C',AND(trigger,p('FurtherDelayAtLeastTen',q),NOT(p('MassServiceDisruption',q))),
                     'AdviseExternalOptionsBefore',e,n)
            rule('a.xii',ev('InvestigationCompleted',e),'AdviseResolutionEverydayPracticable',e)
            rule('a.xiii',AND(ev('ResolutionAccepted',e),NOT(p('AlternativeTimeframeAgreed',q)),
                             NOT(p('NecessaryConsumerActionIncomplete',q))),
                 'CompleteAllNecessaryWithin',e,10)
            rule('a.xv',AND(ev('ClosedWithConsent',e),p('WrittenConfirmationRequestedAtClosure',q)),
                 'SendWrittenConfirmationWithin',e,5)
            for trigger_kind in ['TimeframeDissatisfactionTold','UrgentTreatmentRequested']:
                for name in ['AdviseInternalPrioritisation','AdviseInternalEscalation']:
                    rule('b',ev(trigger_kind,e),name)
            for trigger_kind in ['ProgressDissatisfactionTold','ResolutionDissatisfactionTold','FurtherOptionsAsked']:
                for name in ['AdviseInternalEscalation','AdviseExternalOptions']:
                    rule('c',ev(trigger_kind,e),name)
    return norms
