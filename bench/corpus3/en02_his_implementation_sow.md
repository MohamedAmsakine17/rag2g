# Statement of Work — MedTrak 5 Hospital Information System

**Contract reference:** SI-2026/007  |  **Purchase order:** BC-2026-0318  |  **Version:** 1.3 (final, 28 April 2026)

**Customer:** Oued Sebrine Regional Hospital Network (OSRHN), 12 Avenue des Orangers, Kasbat Nour
**Supplier:** Nimbus Health Informatics SAS, 41 quai Perrache, 69002 Lyon, France

---

## 1. Purpose

This Statement of Work (SOW) describes the services Nimbus Health Informatics will deliver to implement the MedTrak 5 hospital information system across the Network's three facilities. It forms an integral part of contract SI-2026/007 and prevails over the supplier's standard proposal where the two differ.

## 2. Scope

The implementation covers the following MedTrak 5 modules:

- patient administration (admission, discharge, transfer) and a single master patient index for all three sites;
- electronic medical record for inpatient and outpatient care, including nursing charts and order entry;
- pharmacy and stock management, interfaced with the central pharmacy's warehouse;
- laboratory interface (HL7 v2.5) with the analysers at the Kasbat Nour and Tiznar laboratories;
- radiology worklist and results integration (DICOM Modality Worklist) with the new MRI and CT equipment supplied by Blue Cedar Medical Imaging;
- billing and reporting, including the monthly activity dashboards required by the Regional Health Directorate.

Out of scope: payroll, general ledger accounting and the dialysis centre's own systems.

## 3. Licences and infrastructure

The contract includes **450 concurrent user licences**. Servers are hosted in the Network's data room at the Kasbat Nour Regional Hospital Centre; the Network provides the virtualisation platform, network connectivity and backup storage. The supplier provides the database configuration, application servers and the disaster-recovery runbook.

## 4. Milestones

| # | Milestone | Target date | Payment |
|---|-----------|-------------|---------|
| M1 | Project kick-off and detailed planning | 4 May 2026 | 20 % |
| M2 | Infrastructure ready and test environment delivered | 30 June 2026 | 20 % |
| M3 | Legacy data migrated and validated (patients, stock) | 15 October 2026 | 25 % |
| M4 | Go-live, Kasbat Nour Regional Hospital Centre | 1 December 2026 | 25 % |
| M5 | Go-live, Tiznar Provincial Hospital and Imintal | 15 February 2027 | — |
| M6 | Final acceptance after 60 days of stable operation | 30 April 2027 | 10 % |

The total contract value is **TZD 6,780,000.00 excluding VAT** (TZD 8,136,000.00 including 20 % VAT). Payments are released only against a milestone acceptance certificate signed by the Network's CIO.

## 5. Training

Nimbus trains a group of super-users (two per department) using a train-the-trainer approach. Super-users then train end users, with Nimbus trainers present on site during the two weeks before each go-live. Training material is delivered in French and Arabic.

## 6. Service levels after go-live

| Priority | Definition | Response time | Resolution target |
|----------|-----------|---------------|-------------------|
| P1 | System or critical module unavailable for a whole site | 30 minutes | 4 hours |
| P2 | Major function degraded, workaround exists | 4 hours | 1 business day |
| P3 | Minor issue or question | 1 business day | 10 business days |

Support is reachable 24/7 through the supplier hotline **+33 4 72 55 18 99** and the online service portal. Service credits of 2 % of the annual maintenance fee apply for each P1 incident resolved later than target, capped at 20 %.

## 7. Governance and contacts

| Role | Name | Organisation |
|------|------|--------------|
| Project sponsor | Dr Layla Tazi, Director General | OSRHN |
| Customer project manager | Omar Lahlou, Chief Information Officer | OSRHN |
| Network and security | Soukaina Belhaj, Network Engineer | OSRHN |
| Implementation Lead | Daniel Mercer | Nimbus Health Informatics |
| Account Manager | Priya Raman | Nimbus Health Informatics |

A steering committee meets monthly; the project team meets weekly. Change requests follow the change-control procedure in Annex C and require written approval by both project managers before any work starts.

## 8. Acceptance

Each milestone is accepted when the agreed test scripts pass with no open P1 or P2 defect. The Network has ten business days to accept or reject a deliverable, stating its reasons in writing.

*Approved for the Customer:* O. Lahlou — *Approved for the Supplier:* D. Mercer
