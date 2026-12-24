"""Deal terms compiled by hand from public announcements in the Lab 11 notebook (US deals, 2012-2017).

ticker | target | acquirer | acquirer ticker | announced | cash per share | exchange ratio | flags | outcome | resolved |
revisions (date:cash:ratio) | completion guidance at announcement
flags   O overlap  R regulator  X foreign buyer  F financial buyer  T tender  E election/CVR  N unlisted component
outcome C completed  F failed  S superseded by a higher bid  P pending at the end of the window

The algorithm never reads a row before its announcement date, and never uses 'outcome' or 'resolved' before the resolution date.
"""

DEALS_RAW = """
BHI|Baker Hughes|Halliburton|HAL|2014-11-17|19|1.12|O|F|2016-05-01||2015H2
ODP|Office Depot|Staples|SPLS|2015-02-04|7.25|0.2188|O|F|2016-05-10||2015-12
CI|Cigna|Anthem|ANTM|2015-07-24|103.40|0.5152|OR|F|2017-02-14||2016H2
HUM|Humana|Aetna|AET|2015-07-03|125|0.8375|OR|F|2017-02-14||2016H2
WMB|Williams Companies|Energy Transfer Equity|ETE|2015-09-28|8|1.5274|O|F|2016-06-29||2016H1
AGN|Allergan plc|Pfizer|PFE|2015-11-23|0|11.3|O|F|2016-04-06||2016H2
TWC|Time Warner Cable|Comcast|CMCSA|2014-02-13|0|2.875|OR|F|2015-04-24||2014-12
HE|Hawaiian Electric Industries|NextEra Energy|NEE|2014-12-03|8.50|0.2413|RN|F|2016-07-18||2015-12
KLAC|KLA-Tencor|Lam Research|LRCX|2015-10-21|32|0.5|O|F|2016-10-05||2016-06
MDP|Meredith|Media General|MEG|2015-09-08|34.57|1.5214|R|F|2016-01-27||2016-06
VSLR|Vivint Solar|SunEdison||2015-07-20|16.50|0|N|F|2016-03-08|2015-12-09:14.50:0|2015Q4
PRE|PartnerRe|Axis Capital|AXS|2015-01-26|11.50|2.18|OR|S|2015-08-03|2015-05-04:17.50:2.18|2015H2
PMCS|PMC-Sierra|Skyworks||2015-10-05|10.50|0|O|S|2015-11-24|2015-10-30:11.60:0|2016H1
PLCM|Polycom|Mitel Networks|MITL|2016-04-15|3.12|1.31|OX|S|2016-07-08||2016Q3
PBY|Pep Boys|Bridgestone||2015-10-26|15.00|0|TOX|S|2015-12-30|2015-12-11:15.50:0;2015-12-24:17.00:0|2016Q1
PMCS|PMC-Sierra|Microsemi|MSCC|2015-11-24|9.22|0.0771|TO|C|2016-01-15||
PLCM|Polycom|Siris Capital||2016-07-08|12.50|0|F|C|2016-09-27||
PBY|Pep Boys|Icahn Enterprises||2015-12-30|18.50|0|TF|C|2016-02-04||
PRE|PartnerRe|Exor||2015-08-03|140.50|0|RXF|C|2016-03-18||2016Q1
TWC|Time Warner Cable|Charter Communications|CHTR|2015-05-26|100|0.5409|OR|C|2016-05-18||2015-12
FDO|Family Dollar|Dollar Tree|DLTR|2014-07-28|59.60|0.2484|O|C|2015-07-06||
DTV|DirecTV|AT&T|T|2014-05-18|28.50|1.892|OR|C|2015-07-24||2015H1
HCBK|Hudson City Bancorp|M&T Bank|MTB|2012-08-27|0|0.08403|OR|C|2015-11-01||2013H1
SIAL|Sigma-Aldrich|Merck KGaA||2014-09-22|140|0|OX|C|2015-11-18||2015H1
TRW|TRW Automotive|ZF Friedrichshafen||2014-09-15|105.60|0|X|C|2015-05-15||2015H1
CNL|Cleco|Macquarie consortium||2014-10-20|55.37|0|RXF|C|2016-04-13||2015H2
POM|Pepco Holdings|Exelon||2014-04-30|27.25|0|R|C|2016-03-23||2015H1
ADVS|Advent Software|SS&C||2015-02-02|44.25|0|O|C|2015-07-08||2015Q2
HSP|Hospira|Pfizer||2015-02-05|90|0|O|C|2015-09-03||2015H2
XLS|Exelis|Harris|HRS|2015-02-06|16.625|0.1025|O|C|2015-05-29||2015-06
OWW|Orbitz Worldwide|Expedia||2015-02-12|12|0|O|C|2015-09-17||2015H2
ELX|Emulex|Avago||2015-02-25|8|0|TO|C|2015-05-05||
PPO|Polypore|Asahi Kasei||2015-02-23|60.50|0|OX|C|2015-08-26||
MVNR|Mavenir Systems|Mitel Networks|MITL|2015-03-02|11.08|0.675|TX|C|2015-04-29||
FSL|Freescale Semiconductor|NXP Semiconductors|NXPI|2015-03-02|6.25|0.3521|OX|C|2015-12-07||2015H2
ARUN|Aruba Networks|Hewlett-Packard||2015-03-02|24.67|0|O|C|2015-05-19||2015H2
PCYC|Pharmacyclics|AbbVie||2015-03-04|261.25|0|T|C|2015-05-26||2015-06
RTI|RTI International Metals|Alcoa|AA|2015-03-09|0|2.8315|O|C|2015-07-23||
LTM|Life Time Fitness|Leonard Green / TPG||2015-03-16|72.10|0|F|C|2015-06-10||2015Q3
VTSS|Vitesse Semiconductor|Microsemi||2015-03-18|5.28|0|TO|C|2015-04-28||
CTRX|Catamaran|UnitedHealth||2015-03-30|61.50|0|O|C|2015-07-23||2015Q4
ASPX|Auspex Pharmaceuticals|Teva||2015-03-30|101|0|TX|C|2015-05-05||
HPTX|Hyperion Therapeutics|Horizon Pharma||2015-03-30|46|0|TX|C|2015-05-07||
INFA|Informatica|Permira / CPPIB||2015-04-07|48.75|0|FX|C|2015-08-06||2015Q3
EXL|Excel Trust|Blackstone||2015-04-10|15.85|0|F|C|2015-07-31||2015H2
AEC|Associated Estates|Brookfield||2015-04-22|28.75|0|FX|C|2015-08-07||2015H2
IGTE|iGate|Capgemini||2015-04-27|48|0|OX|C|2015-07-01||2015H2
OVTI|OmniVision|Hua Capital consortium||2015-04-30|29.75|0|XF|C|2016-01-28||2016H1
GEVA|Synageva BioPharma|Alexion|ALXN|2015-05-06|115|0.6581|T|C|2015-06-22||2015-06
MCRL|Micrel|Microchip||2015-05-07|14|0|O|C|2015-08-03||
QLTY|Quality Distribution|Apax Partners||2015-05-07|16|0|F|C|2015-08-18||
ROSE|Rosetta Resources|Noble Energy|NBL|2015-05-11|0|0.542|O|C|2015-07-20||2015Q3
AOL|AOL|Verizon||2015-05-12|50|0|T|C|2015-06-23||2015-07
PLL|Pall|Danaher||2015-05-13|127.20|0||C|2015-08-31||2015-12
ANN|Ann Inc|Ascena Retail|ASNA|2015-05-18|37.34|0.68|O|C|2015-08-21||2015H2
GTI|GrafTech|Brookfield||2015-05-18|5.05|0|TFX|C|2015-08-17||
OCR|Omnicare|CVS Health||2015-05-21|98|0|O|C|2015-08-18||2015-12
RALY|Rally Software|CA Technologies||2015-05-27|19.50|0|T|C|2015-07-08||
BRCM|Broadcom|Avago|AVGO|2015-05-28|27.25|0.2189|OE|C|2016-02-01||2016Q1
ALTR|Altera|Intel||2015-06-01|54|0|O|C|2015-12-28||
OMG|OM Group|Apollo / Platform||2015-06-01|34|0|F|C|2015-10-28||
HCC|HCC Insurance|Tokio Marine||2015-06-10|78|0|RX|C|2015-10-27||2015Q4
TRAK|Dealertrack|Cox Automotive||2015-06-15|63.25|0|T|C|2015-10-01||2015Q3
KYTH|Kythera|Allergan||2015-06-17|75|0||C|2015-10-01||2015Q3
HME|Home Properties|Lone Star||2015-06-22|75.23|0|F|C|2015-10-07||2015Q4
TW|Towers Watson|Willis Group|WSH|2015-06-30|4.87|2.6490|OX|C|2016-01-04|2015-11-19:10.00:2.6490|2015-12
CB|Chubb|ACE Limited|ACE|2015-07-01|62.93|0.6019|ORX|C|2016-01-14||2016Q1
XOOM|Xoom|PayPal||2015-07-01|25|0|R|C|2015-11-12||2015Q4
HNT|Health Net|Centene|CNC|2015-07-02|28.25|0.622|OR|C|2016-03-24||2016-01
MWE|MarkWest Energy|MPLX|MPLX|2015-07-13|3.37|1.09|O|C|2015-12-04|2015-11-10:5.21:1.09;2015-11-16:6.20:1.09|2015Q4
REMY|Remy International|BorgWarner||2015-07-13|29.50|0|O|C|2015-11-10||2015Q4
RCPT|Receptos|Celgene||2015-07-14|232|0|T|C|2015-08-27||2015Q3
THOR|Thoratec|St. Jude Medical||2015-07-22|63.50|0||C|2015-10-08||2015Q4
SFG|StanCorp Financial|Meiji Yasuda||2015-07-24|115|0|RX|C|2016-03-07||2016Q1
CYT|Cytec|Solvay||2015-07-29|75.25|0|OX|C|2015-12-09||2015Q4
IPCM|IPC Healthcare|TeamHealth||2015-08-04|80.25|0|O|C|2015-11-23||2015Q4
MRGE|Merge Healthcare|IBM||2015-08-06|7.13|0||C|2015-10-13||2015-12
PCP|Precision Castparts|Berkshire Hathaway||2015-08-10|235|0||C|2016-01-29||2016Q1
SYA|Symetra Financial|Sumitomo Life||2015-08-11|32|0|RX|C|2016-02-01||2016Q1
HILL|Dot Hill Systems|Seagate||2015-08-18|9.75|0|TO|C|2015-10-06||2015Q4
STNR|Steiner Leisure|Catterton||2015-08-21|65|0|F|C|2015-12-09||2015Q4
GAS|AGL Resources|Southern Company||2015-08-24|66|0|R|C|2016-07-01||2016H2
CAM|Cameron International|Schlumberger|SLB|2015-08-26|14.44|0.716|O|C|2016-04-01||2016Q1
PSEM|Pericom|Diodes||2015-09-03|17|0|O|C|2015-11-24|2015-11-06:17.75:0|2015Q4
TE|TECO Energy|Emera||2015-09-04|27.55|0|RX|C|2016-07-01||2016-06
BEE|Strategic Hotels|Blackstone||2015-09-08|14.25|0|F|C|2015-12-11||2015Q4
CNW|Con-way|XPO Logistics||2015-09-09|47.60|0|TO|C|2015-10-30||2015-10
PGI|Premiere Global|Siris Capital||2015-09-10|14|0|F|C|2015-12-08||
SLH|Solera|Vista Equity||2015-09-13|55.85|0|F|C|2016-03-03||2016Q1
SIRO|Sirona Dental|Dentsply|XRAY|2015-09-15|0|1.8142|O|C|2016-02-29||2016Q1
CVC|Cablevision|Altice||2015-09-17|34.90|0|RX|C|2016-06-21||2016H1
RENT|Rentrak|comScore|SCOR|2015-09-29|0|1.15|O|C|2016-01-29||2016Q1
EZCH|EZchip Semiconductor|Mellanox||2015-09-30|25.50|0|OX|C|2016-02-23||2015Q4
BMR|BioMed Realty|Blackstone||2015-10-08|23.75|0|F|C|2016-01-27||2016Q1
UTIW|UTi Worldwide|DSV||2015-10-09|7.10|0|OX|C|2016-01-22||2016Q1
EMC|EMC (cash leg plus VMware)|Dell|VMW|2015-10-12|24.05|0.111|FE|C|2016-09-07||2016H2
WPP|Wausau Paper|SCA||2015-10-13|10.25|0|OX|C|2016-01-21||2016Q1
SNDK|SanDisk|Western Digital|WDC|2015-10-21|67.50|0.2387|O|C|2016-05-12||2016Q3
SWI|SolarWinds|Silver Lake / Thoma Bravo||2015-10-21|60.10|0|F|C|2016-02-05||2016Q1
PNY|Piedmont Natural Gas|Duke Energy||2015-10-26|60|0|R|C|2016-10-03||2016-12
DMND|Diamond Foods|Snyder's-Lance|LNCE|2015-10-28|12.50|0.775|O|C|2016-02-29||2016Q1
FNFG|First Niagara|KeyCorp|KEY|2015-10-30|2.30|0.680|OR|C|2016-08-01||2016Q3
CTCT|Constant Contact|Endurance International||2015-11-02|32|0|O|C|2016-02-09||2016Q1
MDAS|MedAssets|Pamplona Capital||2015-11-02|31.35|0|F|C|2016-01-27||2016Q1
DYAX|Dyax|Shire||2015-11-02|37.30|0|OXE|C|2016-01-22||2016H1
HTCH|Hutchinson Technology|TDK||2015-11-02|3.62|0|OXE|C|2016-10-05||2016Q1
KING|King Digital|Activision Blizzard||2015-11-03|18|0||C|2016-02-23||2016H1
AWAY|HomeAway|Expedia|EXPE|2015-11-04|10.15|0.2065|TO|C|2015-12-15||2016Q1
ZSPH|ZS Pharma|AstraZeneca||2015-11-06|90|0|TX|C|2015-12-17||2015-12
FGL|Fidelity & Guaranty Life|Anbang||2015-11-09|26.80|0|RX|P|||2016Q2
OCAT|Ocata Therapeutics|Astellas||2015-11-10|8.50|0|TX|C|2016-02-10||
RNDY|Roundy's|Kroger||2015-11-11|3.60|0|TO|C|2015-12-18||2015-12
HOT|Starwood Hotels|Marriott|MAR|2015-11-16|2.00|0.92|O|C|2016-09-23|2016-03-21:21.00:0.80|2016-06
ARG|Airgas|Air Liquide||2015-11-17|143|0|OX|C|2016-05-23||
FCS|Fairchild Semiconductor|ON Semiconductor||2015-11-18|20|0|TO|C|2016-09-19||2016Q2
TSYS|TeleCommunication Systems|Comtech||2015-11-23|5|0|T|C|2016-02-23||2016Q1
BDBD|Boulder Brands|Pinnacle Foods||2015-11-24|11|0|TO|C|2016-01-15||2016Q1
WIBC|Wilshire Bancorp|BBCN Bancorp|BBCN|2015-12-07|0|0.7034|OR|C|2016-07-29||2016-06
GMCR|Keurig Green Mountain|JAB Holding||2015-12-07|92|0|FX|C|2016-03-03||2016Q1
BLT|Blount International|American Securities||2015-12-10|10|0|F|C|2016-04-12||2016H1
JAH|Jarden|Newell Rubbermaid|NWL|2015-12-14|21|0.862|O|C|2016-04-15||2016Q2
IRC|Inland Real Estate|DRA Advisors||2015-12-15|10.60|0|F|C|2016-03-30||2016H1
HPY|Heartland Payment|Global Payments|GPN|2015-12-15|53.28|0.6687|O|C|2016-04-25||2016Q2
AFFX|Affymetrix|Thermo Fisher||2016-01-08|14|0|O|C|2016-03-31||2016Q2
BXLT|Baxalta|Shire|SHPG|2016-01-11|18|0.1482|OX|C|2016-06-03||2016-06
ATML|Atmel|Microchip||2016-01-19|8.15|0|O|C|2016-04-04||2016Q2
TLMR|Talmer Bancorp|Chemical Financial|CHFC|2016-01-26|1.61|0.4725|OR|C|2016-08-31||2016H2
FMER|FirstMerit|Huntington|HBAN|2016-01-26|5.00|1.72|OR|C|2016-08-16||2016Q3
MEG|Media General|Nexstar|NXST|2016-01-27|10.55|0.1249|ORE|C|2017-01-17||2016Q4
ALR|Alere|Abbott||2016-02-01|56|0|O|P|||
STR|Questar|Dominion||2016-02-01|25|0|R|C|2016-09-16||2016-12
LF|LeapFrog|VTech||2016-02-05|1.00|0|TOX|C|2016-04-04||
APOL|Apollo Education|Apollo Global / Vistria||2016-02-08|9.50|0|FR|C|2017-02-01|2016-05-01:10.00:0|2016-08
EDE|Empire District Electric|Algonquin||2016-02-09|34|0|RX|C|2017-01-01||2017Q1
ADT|ADT|Apollo||2016-02-16|42|0|F|C|2016-05-02||2016-06
IM|Ingram Micro|Tianjin Tianhai (HNA)||2016-02-17|38.90|0|X|C|2016-12-05||2016H2
NEWP|Newport|MKS Instruments||2016-02-23|23|0|O|C|2016-04-29||2016Q2
POWR|PowerSecure|Southern Company||2016-02-24|18.75|0||C|2016-05-09||2016Q2
RSE|Rouse Properties|Brookfield||2016-02-25|18.25|0|FX|C|2016-07-06||2016Q3
CKP|Checkpoint Systems|CCL Industries||2016-03-02|10.15|0|X|C|2016-05-13||2016Q2
CKEC|Carmike Cinemas|AMC Entertainment||2016-03-03|30|0|O|C|2016-12-21|2016-07-25:33.06:0|2016-12
TUMI|Tumi|Samsonite||2016-03-04|26.75|0|OX|C|2016-08-01||2016H2
TFM|The Fresh Market|Apollo||2016-03-14|28.50|0|TF|C|2016-04-27||2016Q2
RSTI|Rofin-Sinar|Coherent||2016-03-16|32.50|0|O|C|2016-11-07||
CPGX|Columbia Pipeline|TransCanada||2016-03-17|25.50|0|OX|C|2016-07-01||2016H2
VAL|Valspar|Sherwin-Williams||2016-03-20|113|0|O|P|||2017Q1
VA|Virgin America|Alaska Air||2016-04-04|57|0|OR|C|2016-12-14||2017-01
RKUS|Ruckus Wireless|Brocade|BRCD|2016-04-04|6.45|0.75|TO|C|2016-05-27||2016Q3
AFOP|Alliance Fiber Optic|Corning||2016-04-07|18.50|0|T|C|2016-06-06||2016Q2
HTS|Hatteras Financial|Annaly|NLY|2016-04-11|5.55|0.9894|TO|C|2016-07-12||2016Q3
CVT|Cvent|Vista Equity||2016-04-18|36|0|F|C|2016-11-29||2016Q3
LXK|Lexmark|Apex / PAG||2016-04-19|40.50|0|XF|C|2016-11-29||2016H2
EXAM|ExamWorks|Leonard Green||2016-04-27|35.05|0|F|C|2016-07-27||2016Q3
DWA|DreamWorks Animation|Comcast||2016-04-28|41|0||C|2016-08-22||2016-12
STJ|St. Jude Medical|Abbott|ABT|2016-04-28|46.75|0.8708|O|C|2017-01-04||2016Q4
TXTR|Textura|Oracle||2016-04-28|26|0|T|C|2016-06-10||
OPWR|Opower|Oracle||2016-05-02|10.30|0|T|C|2016-06-14||
KKD|Krispy Kreme|JAB Holding||2016-05-09|21|0|FX|C|2016-07-27||2016Q3
ANAC|Anacor|Pfizer||2016-05-16|99.25|0|T|C|2016-06-24||2016Q3
MRD|Memorial Resource Development|Range Resources|RRC|2016-05-16|0|0.375|O|C|2016-09-16||2016H2
SAAS|inContact|NICE Systems||2016-05-18|14|0|OX|C|2016-11-14||2016H2
MESG|Xura|Siris Capital||2016-05-23|25|0|F|C|2016-08-19||2016Q3
XNPT|XenoPort|Arbor Pharmaceuticals||2016-05-23|7.03|0|T|C|2016-07-05||
FEIC|FEI Company|Thermo Fisher||2016-05-27|107.50|0|O|C|2016-09-19||2017Q1
CPXX|Celator|Jazz Pharmaceuticals||2016-05-31|30.25|0|T|C|2016-07-12||2016Q3
MKTO|Marketo|Vista Equity||2016-05-31|35.25|0|F|C|2016-08-16||2016Q3
WR|Westar Energy|Great Plains Energy|GXP|2016-05-31|51|0.2709|R|P|||2017H1
DWRE|Demandware|Salesforce||2016-06-01|75|0|T|C|2016-07-11||2016-07
QLIK|Qlik Technologies|Thoma Bravo||2016-06-02|30.50|0|F|C|2016-08-22||2016Q3
TLN|Talen Energy|Riverstone||2016-06-03|14|0|RF|C|2016-12-06||2016-12
LDRH|LDR Holding|Zimmer Biomet||2016-06-07|37|0|TO|C|2016-07-13||2016Q3
AXLL|Axiall|Westlake Chemical||2016-06-10|33|0|O|C|2016-08-31||2016Q4
LNKD|LinkedIn|Microsoft||2016-06-13|196|0||C|2016-12-08||2016-12
RDEN|Elizabeth Arden|Revlon||2016-06-16|14|0|O|C|2016-09-07||2016-12
ASEI|American Science & Engineering|OSI Systems||2016-06-21|37|0|O|C|2016-09-09||
HTWR|HeartWare|Medtronic||2016-06-27|58|0|T|C|2016-08-23||2016Q3
DRII|Diamond Resorts|Apollo||2016-06-29|30.25|0|TF|C|2016-09-02||2016-09
PVTB|PrivateBancorp|CIBC|CM|2016-06-29|18.80|0.3657|RX|P||2017-03-30:24.20:0.4176|2017Q1
NTK|Nortek|Melrose||2016-07-06|86|0|TX|C|2016-08-31||
AVG|AVG Technologies|Avast||2016-07-07|25|0|TOX|C|2016-09-30||2016-10
WWAV|WhiteWave Foods|Danone||2016-07-07|56.25|0|OX|P|||2016-12
SGNT|Sagent Pharmaceuticals|Nichi-Iko||2016-07-11|21.75|0|TX|C|2016-08-29||2016H2
JOY|Joy Global|Komatsu||2016-07-21|28.30|0|OX|P|||2017-06
RLYP|Relypsa|Galenica||2016-07-21|32|0|TX|C|2016-09-01||2016Q3
OUTR|Outerwall|Apollo||2016-07-25|52|0|TF|C|2016-09-27||2016Q3
LLTC|Linear Technology|Analog Devices|ADI|2016-07-26|46|0.2321|O|C|2017-03-10||2017H1
EPIQ|Epiq Systems|OMERS / Harvest||2016-07-27|16.50|0|FX|C|2016-09-30||
SQNM|Sequenom|LabCorp||2016-07-27|2.40|0|TO|C|2016-09-07||2016-12
N|NetSuite|Oracle||2016-07-28|109|0|TO|C|2016-11-07||2016-12
FLTX|Fleetmatics|Verizon||2016-08-01|60|0|O|C|2016-11-07||2016Q4
SCTY|SolarCity|Tesla|TSLA|2016-08-01|0|0.110||C|2016-11-21||2016Q4
SZMK|Sizmek|Vector Capital||2016-08-03|3.90|0|TF|C|2016-09-27||2016Q4
MFRM|Mattress Firm|Steinhoff||2016-08-07|64|0|TX|C|2016-09-16||2016Q3
EVER|EverBank|TIAA||2016-08-08|19.50|0|R|P|||2017H1
MWW|Monster Worldwide|Randstad||2016-08-09|3.40|0|TOX|C|2016-11-01||2016Q4
PGND|Press Ganey|EQT||2016-08-09|40.50|0|FX|C|2016-10-21||2016Q4
PPS|Post Properties|Mid-America Apartment|MAA|2016-08-15|0|0.71|O|C|2016-12-01||2016Q4
GK|G&K Services|Cintas||2016-08-16|97.50|0|O|C|2017-03-21||
SEMI|SunEdison Semiconductor|GlobalWafers||2016-08-18|12|0|OX|C|2016-12-02||2016-12
MDVN|Medivation|Pfizer||2016-08-22|81.50|0|T|C|2016-09-28||2016Q4
RAX|Rackspace|Apollo||2016-08-26|32|0|F|C|2016-11-03||2016Q4
ININ|Interactive Intelligence|Genesys||2016-08-31|60.50|0|OF|C|2016-12-01||2016-12
SE|Spectra Energy|Enbridge|ENB|2016-09-06|0|0.984|OX|C|2017-02-27||2017Q1
CPHD|Cepheid|Danaher||2016-09-06|53|0|O|C|2016-11-04||2016-12
RPTP|Raptor Pharmaceutical|Horizon Pharma||2016-09-12|9|0|TX|C|2016-10-25||2016Q4
ISIL|Intersil|Renesas||2016-09-13|22.50|0|OX|C|2017-02-24||2017H1
VTAE|Vitae Pharmaceuticals|Allergan||2016-09-14|21|0|T|C|2016-10-25||2016-12
MON|Monsanto|Bayer||2016-09-14|128|0|OX|P|||2017-12
BLOX|Infoblox|Vista Equity||2016-09-19|26.50|0|TF|C|2016-11-07||2016Q4
DTSI|DTS|Tessera||2016-09-20|42.50|0||C|2016-12-01||2016Q4
WCIC|WCI Communities|Lennar||2016-09-22|23.50|0|O|C|2017-02-10||2017Q1
CHMT|Chemtura|Lanxess||2016-09-26|33.50|0|OX|P|||2017-06
CAB|Cabela's|Bass Pro Shops||2016-10-03|65.50|0|O|P|||2017H1
ENH|Endurance Specialty|Sompo||2016-10-05|93|0|RX|C|2017-03-28||2017Q1
BEAV|B/E Aerospace|Rockwell Collins|COL|2016-10-23|34.10|0.3101|O|P|||2017H1
TWX|Time Warner|AT&T|T|2016-10-22|53.75|1.437|R|P|||2017-12
GNW|Genworth Financial|China Oceanwide||2016-10-23|5.43|0|RX|P|||2017-06
LVLT|Level 3|CenturyLink|CTL|2016-10-31|26.50|1.4286|OR|P|||2017Q3
BRCD|Brocade|Broadcom||2016-11-02|12.75|0|O|P|||2017H2
IQNT|Inteliquent|GTCR||2016-11-02|23|0|RF|C|2017-02-10||2017Q1
NILE|Blue Nile|Bain Capital||2016-11-07|40.75|0|F|C|2017-02-17||2017Q1
TUBE|TubeMogul|Adobe||2016-11-10|14|0|TO|C|2016-12-19||
HAR|Harman|Samsung||2016-11-14|112|0|X|C|2017-03-10||2017-06
MENT|Mentor Graphics|Siemens||2016-11-14|37.25|0|X|C|2017-03-30||2017Q2
EQY|Equity One|Regency Centers|REG|2016-11-14|0|0.45|O|C|2017-03-01||2017Q1
HW|Headwaters|Boral||2016-11-20|24.25|0|OX|P|||2017-06
LOCK|LifeLock|Symantec||2016-11-20|24|0|O|C|2017-02-09||2017Q1
CLC|CLARCOR|Parker Hannifin||2016-12-01|83|0|O|C|2017-02-28||2017Q1
VASC|Vascular Solutions|Teleflex||2016-12-02|56|0|O|C|2017-02-17||2017H1
IL|Intralinks|Synchronoss||2016-12-06|13|0|T|C|2017-01-19||2017Q1
INVN|InvenSense|TDK||2016-12-21|13|0|OX|P|||
NSR|Neustar|Golden Gate Capital||2016-12-14|33.50|0|F|P|||2017Q3
MJN|Mead Johnson|Reckitt Benckiser||2017-02-10|90|0|X|P|||2017Q3
RAD|Rite Aid|Walgreens Boots Alliance||2015-10-27|9|0|O|P||2017-01-30:6.50:0|2016H2
WOOF|VCA|Mars||2017-01-09|93|0|O|P|||2017Q3
ARIA|ARIAD Pharmaceuticals|Takeda||2017-01-09|24|0|TX|C|2017-02-16||2017-02
CLCD|CoLucid|Eli Lilly||2017-01-18|46.50|0|T|C|2017-03-01||2017Q1
AWH|Allied World|Fairfax||2016-12-19|54|0|RX|P|||2017Q2
CEB|CEB|Gartner|IT|2017-01-05|54|0.2284|O|P|||2017H1
SCAI|Surgical Care Affiliates|UnitedHealth||2017-01-09|57|0||C|2017-03-24||2017H1
CYNO|Cynosure|Hologic||2017-02-14|66|0|T|C|2017-03-22||2017Q1
KFX|Kofax|Lexmark||2015-03-24|11|0|OX|C|2015-05-21||2015Q2
ICEL|Cellular Dynamics|Fujifilm||2015-03-30|16.50|0|TX|C|2015-05-01||2015Q2
ZEP|Zep|New Mountain Capital||2015-04-08|20.05|0|F|C|2015-06-26||2015Q3
PKT|Procera Networks|Francisco Partners||2015-04-22|11.50|0|TF|C|2015-06-05||2015Q2
AEPI|AEP Industries|Berry Plastics|BERY|2016-08-25|55|1.25055|OE|C|2017-01-20||2016Q4
ACAT|Arctic Cat|Textron||2017-01-25|18.50|0|T|C|2017-03-06||2017Q1
""".strip()
