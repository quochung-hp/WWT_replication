# data/raw: manifest

Every raw file the package reads, with its SHA-256. Verify with `python survey/check_raw.py`; rewrite with `python survey/check_raw.py --write`.

The files are as downloaded, except that the document properties naming agency staff, their folders and printers were removed (`tools/clean_metadata.py`; `data/metadata_cleaning.csv` lists those files with their SHA-256 as downloaded and as shipped). Derived files are written to `data/`.

## `hrd/`

能力開発基本調査 事業所調査, FY2006-FY2025 (MHLW)  
Source: https://www.e-stat.go.jp/stat-search/files?toukei=00450451&tstat=000001031190  
96 files, 3.1 MB

> Fetched by `fetch_hrd.py`: skill succession, training problems, OFF-JT / planned-OJT incidence, by industry and size.

| File | Bytes | SHA-256 |
|---|---:|---|
| `hrd/2006/hrd2006_e03.xls` | 20,992 | `e439350b6436b9544ea258d24544f4d745983efa699c35025535d61925dfa861` |
| `hrd/2006/hrd2006_e04.xls` | 23,040 | `364ff7f9a0dacb9e7c2193c4b95e2ef4c9402f3680f65c0779a14a368574f128` |
| `hrd/2006/hrd2006_e05.xls` | 28,160 | `7e40f5e324fa155e53668b30739106e71868beb90347dd705eacd8b5e2271bdc` |
| `hrd/2006/hrd2006_e06.xls` | 29,696 | `0a131c2c8351c66ce1b7760884d3c08ffc782efeaa8c44f9f16d13dedf8a143e` |
| `hrd/2006/hrd2006_e10.xls` | 23,552 | `39c28de8f7173ab7832833d83ebb1a396cb8574e165397c5f24b7dffbafeb6fb` |
| `hrd/2006/hrd2006_e18.xls` | 26,112 | `abc5a62a47f56e5c01ee5e92e99fc0f987e90a85acfe80c4fa0842c81b2b0b43` |
| `hrd/2006/hrd2006_e19.xls` | 30,720 | `47413d00acb19bfe703f7d2fe74931eda1ab11bd60cc83487254ec973e91d2a4` |
| `hrd/2006/hrd2006_e20.xls` | 23,040 | `9915cc775bcecb21b3a6df1ddd99d4f1df5b3d5b2213977fa43e58ffa30f4343` |
| `hrd/2007/hrd2007_e05.xls` | 21,504 | `659b79f57776191e0bc1d1dab279fc4a5dda60419b41abe67486adf88f0df92f` |
| `hrd/2007/hrd2007_e06.xls` | 26,624 | `a8fee7d120acd0a7aed87f05c4b1bab67260b6dba250d3330b9f898e1b0ba5cc` |
| `hrd/2007/hrd2007_e07.xls` | 38,912 | `53b322ea167bc69d81262d3cde1c57c67d28103281e99bf75f92c466403848c3` |
| `hrd/2007/hrd2007_e14.xls` | 23,552 | `e0635f9e537675736b176de342539e4a43865aaf5199cb43a00276bf9f964bce` |
| `hrd/2007/hrd2007_e25.xls` | 19,968 | `d94417b6b87ba051d18f706820d8ea7552a95d4526964169c44ecb1dc6fde55e` |
| `hrd/2007/hrd2007_e26.xls` | 23,040 | `bc6367177420ba888a434d8eb5b98dea1bd318a259345b5303f6c3699a24d0e4` |
| `hrd/2007/hrd2007_e27.xls` | 24,064 | `2f2df9e0f2717020a22364de1e9446272fb6ec4a9c95c7308ce9826b49f2f021` |
| `hrd/2007/hrd2007_e28.xls` | 23,552 | `220eab97a0b62581b5aabf5277ce39cc9b537061ce1d4e35a393c72823a851e8` |
| `hrd/2008/hrd2008_e03.xls` | 37,376 | `28ac6e61058a5dd79e5e98208b6249e31bdbeda8fb3fd5f33fc1ded78b6c8c41` |
| `hrd/2008/hrd2008_e04.xls` | 90,624 | `326b85890787669afe541b626237dbfa648c0a1bcdddda935f1f12a3fb0a3a1f` |
| `hrd/2008/hrd2008_e07.xls` | 32,256 | `ced3a9de7e1574d70f2bb9951d01e0470952e2bb5b84f79a454c25b812450030` |
| `hrd/2008/hrd2008_e26.xls` | 28,160 | `b14015f12052dad9d270ec650205df830827c0bea0d2ecf5b6b784facb9e8377` |
| `hrd/2008/hrd2008_e27.xls` | 32,768 | `579776ce549eb9caca2afaa52678dfff07cb0397f3289b0b8a0bec9edd9eeb9f` |
| `hrd/2008/hrd2008_e28.xls` | 33,280 | `962676223a1c61449c806314711a828086559e1c71a6b25cf3bf52c253c00df5` |
| `hrd/2008/hrd2008_e29.xls` | 33,792 | `a28578038e47e05944342d058f69d82a52c58b87b1d50867fbea270ec31a2447` |
| `hrd/2009/hrd2009_e01.xls` | 39,936 | `454c959cd375b331b621f18afaec5be721ee51301dd104f0a0b992bdebc11f40` |
| `hrd/2009/hrd2009_e02.xls` | 89,088 | `a3e7d366149800fabd708c87f5989aad937a2299038d40aae321a07670a9c2b7` |
| `hrd/2009/hrd2009_e04.xls` | 40,960 | `5f66e26c8b97c1513cdc58c8d6f292c1225956c22f70878225c27c75cabb8cec` |
| `hrd/2009/hrd2009_e18.xls` | 34,304 | `77866f84bdbaf3ae53207ec95273742183c9593c40ec3aaa850c663462bee3a2` |
| `hrd/2009/hrd2009_e19.xls` | 92,672 | `5395258fcc5bb3b4c3d88994911919b67947c0b138ca19d01ee777be142525db` |
| `hrd/2010/hrd2010_e02.xls` | 32,256 | `f54e9a429fd77e852e0beeea0aa09b254506a24d321a5127a91e68d2fc94fa44` |
| `hrd/2010/hrd2010_e03.xls` | 43,520 | `58bb2802051e1b39e2e77dda35e745eda84a3b2421f303059fc2e00ed4ee8415` |
| `hrd/2010/hrd2010_e05.xls` | 33,280 | `2db2435ceb061daaf219b456e460606dc334356f51a6181b8d86459109b25ca9` |
| `hrd/2010/hrd2010_e22.xls` | 30,208 | `91cdfa8d80736a2eb01acf0e15bb524357aa3166de49000f4d1a6339aebd56ff` |
| `hrd/2010/hrd2010_e23.xls` | 66,048 | `3fb6594bfb93d0dce4bc54f191e91cf948beb6eb769df2a24bbf647f06121c3b` |
| `hrd/2011/hrd2011_e02.xls` | 32,256 | `4bf7b74c073ad5352e453b56fa654bba0a0a537dc0b66d4ff6ba924775ab59a8` |
| `hrd/2011/hrd2011_e03.xls` | 43,520 | `0c4c6b34b2ae3856246bae612ae96dbd8c691f8d69232662779b9af4f652a062` |
| `hrd/2011/hrd2011_e05.xls` | 33,792 | `cd84bdf23c0949127925064e512ec6a4a87954cb6b34c7e9a4a5500ca67b9bfd` |
| `hrd/2011/hrd2011_e26.xls` | 29,184 | `e9aef6e1f0d713d4b6adbcc935443ab47c88280254a9d491467599a2c3959fdc` |
| `hrd/2011/hrd2011_e27.xls` | 65,536 | `c86201a1044b4510bf298929da80e393560c984f841b8c921f28ead9d5e4f366` |
| `hrd/2012/hrd2012_e03.xls` | 45,568 | `bd5543121830015d71b9a10ff3a2fa4ebd656575b0004c49c776b71bbf962ba2` |
| `hrd/2012/hrd2012_e04.xls` | 55,808 | `a12749f9ba65bb1b9bd069b750e9944579a4970950eae5d20c5e8ad4c5b633dd` |
| `hrd/2012/hrd2012_e07.xls` | 32,768 | `f0fdfc63774e640223f8058ddfdaa661c2b18187082d0ab950957a932655e84f` |
| `hrd/2012/hrd2012_e26.xls` | 29,184 | `f3852e5d58d2fbd1c053bf77c70327d70f214617b8fb63a35ae958af80e02548` |
| `hrd/2012/hrd2012_e27.xls` | 64,000 | `be8da9061a198dc854a00608805a211722fb337c0c4989fea3ce6257cf083b87` |
| `hrd/2013/hrd2013_e01.xls` | 39,424 | `597ccbed1281d2172e326add50e60f1e44fa088a6b68a633cd1bc67fca776ef1` |
| `hrd/2013/hrd2013_e02.xls` | 52,224 | `d82d0128c442abc811ba3b3d2487ec7d07cb9c33991d5689f130c4005918904c` |
| `hrd/2013/hrd2013_e05.xls` | 40,960 | `a73b4e80db1207af73733042b5d3f226e0f0c10d6c7ebd32eaeb1e37ba12dcdc` |
| `hrd/2013/hrd2013_e14.xls` | 36,864 | `c78535678566a09474c1d48686efff436314808a58372e34d6ace7a07a4283d4` |
| `hrd/2013/hrd2013_e15.xls` | 76,800 | `fafe2a1a227359ef89831e22e880d3d5de103c70cd2a6bd3556538835911d7d0` |
| `hrd/2014/hrd2014_e01.xlsx` | 14,310 | `654a9a9bdf9a15fcf6608ec388b19ca11bed4a8813017346229074e8a22a48f0` |
| `hrd/2014/hrd2014_e02.xlsx` | 20,523 | `f3438aae62ecbdbbd335a6904cb577fdfeecf27d0375c122b36d8f8c3ae84ff3` |
| `hrd/2014/hrd2014_e07.xlsx` | 15,419 | `c02573b3bb952f2d327e599a05464a0a000ca8ef0836b3cc21d28fa9a84ceab1` |
| `hrd/2014/hrd2014_e18.xlsx` | 16,017 | `fd21f10b265e2c288bfd32eb701d8967a2251ea64162ac6d70891aaf35075d18` |
| `hrd/2015/hrd2015_e01.xls` | 38,400 | `f553e3f4c5b5af2b7699beafa819addecf2bac00969ff9cb1b9e035e272d1e60` |
| `hrd/2015/hrd2015_e02.xls` | 50,176 | `cccdb8eee6ff297b74dd8a17b1252000224e416a71454129a8fe4289a93d9f62` |
| `hrd/2015/hrd2015_e05.xls` | 39,936 | `15ba6b3f3ba7ba11ff1e5a90ec1a977e26544674c8ef53464a4d514e060caea4` |
| `hrd/2015/hrd2015_e16.xls` | 40,960 | `56b6f6767953d884f12b028cab5629c2b393df16e554e47b2eefdbd7f731df97` |
| `hrd/2016/hrd2016_e01.xls` | 39,424 | `75954300dace2d72b0335bbd22a172cf94cb39d01b353fa68ecffaa8bd488a21` |
| `hrd/2016/hrd2016_e02.xls` | 51,712 | `19449abd98a5c5f03f9067c5e603f29fa1de82cfe1813d78d95ccc5e5dc289f1` |
| `hrd/2016/hrd2016_e05.xls` | 41,472 | `4deac18f3fab489606cff2a6d441b0f8d3329c9808a6331de319bde56c75cd09` |
| `hrd/2016/hrd2016_e15.xls` | 35,328 | `697835f5d4c2bc3093e6f676639e8d2dde2a7bb6800c50e8bd71f4b372cf5bad` |
| `hrd/2016/hrd2016_e16.xls` | 41,984 | `8c4c0be7f4ae4c79c226cea3344dcbbe7bc2556c3919db677fcf580376a72e6d` |
| `hrd/2017/hrd2017_e01.xlsx` | 14,636 | `9b26533ea81c4e7dee6dee7a6de4062e76189329134f6ab5881086f9dfc6598b` |
| `hrd/2017/hrd2017_e02.xlsx` | 21,063 | `ea75dc75290d4c76007f9389cff297378e28a4eed2d91e7e04404f48e9afac19` |
| `hrd/2017/hrd2017_e05.xlsx` | 15,876 | `309d2a9a432c43616c96943f79bcce2096605be7c781ad742024b01f2550eba0` |
| `hrd/2017/hrd2017_e19.xlsx` | 16,480 | `2a1fce6fdd737948a2923feb43a6debed5a7389f1563478f2e7e6e760b2aa9ee` |
| `hrd/2018/hrd2018_e01.xlsx` | 22,012 | `ee44aae667183e61bda1310392f8488294576f4313f80d99972b567251750cac` |
| `hrd/2018/hrd2018_e02.xlsx` | 21,468 | `ce9fed36874cf2ee7d773ef1304a3bfe07e8f6b0e60112f5012a62e2a565e4cd` |
| `hrd/2018/hrd2018_e05.xlsx` | 16,151 | `cb399372f5d2122794393db1c4571d8890252dd1b36b4e424b9f420b2d1bc858` |
| `hrd/2018/hrd2018_e16.xlsx` | 29,106 | `2749245d9c55122d6b65a24345d8e0f1f4cae0607c6c1d03b19067c84fad87b4` |
| `hrd/2019/hrd2019_e01.xlsx` | 22,383 | `4c77b8b39a6a5517d5c92831fb64b6b01cf9a3b2f6980af73fdf59fdeabd8d74` |
| `hrd/2019/hrd2019_e02.xlsx` | 22,454 | `1a4ff9dd6f56534767b9c8ca6063142270a0db7d6b4139b0a2036d4b8567461c` |
| `hrd/2019/hrd2019_e05.xlsx` | 16,099 | `8ea93857afba63e3efbcb93b242afc9eb39a82f8fc68848ac612cf1610698d67` |
| `hrd/2019/hrd2019_e15.xlsx` | 26,705 | `21f037e8c253876662b1bdf2da3ac4a7537a9ef6b59839e1002935654d749df2` |
| `hrd/2020/hrd2020_e01.xlsx` | 22,137 | `21150095af5f513f19c5322b8784a3f97795dd602e2338e26778124fecac8ddf` |
| `hrd/2020/hrd2020_e02.xlsx` | 22,063 | `134d74566e7e4a644edd2b1014be31d18a5c34b91d1c62203a07fc6176441981` |
| `hrd/2020/hrd2020_e05.xlsx` | 15,861 | `943240e787afa1d60c1a9e0959c91df57de5b89737424299318310e2fb17ea12` |
| `hrd/2020/hrd2020_e18.xlsx` | 18,663 | `37e39450cc0216f8e0d0af103451be44aea5b4d61337f9b8021b9d68948d9254` |
| `hrd/2021/hrd2021_e01.xlsx` | 22,235 | `fad33bd85143e9f267eeeea655a71a3e4091545e6d373eac41c65ffef7128694` |
| `hrd/2021/hrd2021_e05.xlsx` | 16,064 | `a05549c6e977c7fa25f025367c5f89a46c672a58786d46212fd81b974c973475` |
| `hrd/2021/hrd2021_e17.xlsx` | 18,715 | `5bbce2e8b0a7c529df6f6be62521ca05bf48a5429b543d0163cd04da5ac66c17` |
| `hrd/2022/hrd2022_e01.xlsx` | 23,098 | `4c6454ad6099275978c5ff23e435833e5943efa002ab4a027199a575695c7eb2` |
| `hrd/2022/hrd2022_e02.xlsx` | 22,867 | `f5fe86ce280b44a25079672a490268577aa48625b598a2f6d28c06f2ca5ec283` |
| `hrd/2022/hrd2022_e05.xlsx` | 16,611 | `5f9c236280ee46645aa3c3d1973a4dafc6a25cd4d5fe266de4058334d27a7723` |
| `hrd/2022/hrd2022_e16.xlsx` | 27,364 | `e9634d37709413cb3cf68ebd45b21fab8ee8a7587fc080fbac6059b92842a6ba` |
| `hrd/2023/hrd2023_e01.xlsx` | 23,247 | `1660382de008a981c28eb8cb7cdeb9cf87d69d2c720bed63c740873af6ed5200` |
| `hrd/2023/hrd2023_e02.xlsx` | 23,048 | `2f7ab1c66714ed610858fd5cf3f532219b2cdad697d15081409a9468c2b932c6` |
| `hrd/2023/hrd2023_e05.xlsx` | 16,729 | `74a7f85f828c5cbd5ee19c4f5072f151552133d7c2480fefad937c8e09c13b45` |
| `hrd/2023/hrd2023_e17.xlsx` | 19,408 | `9adf590bec000f8a65f165a84c6c8ea6e29271b7dd1a46a7aeac052a842aae85` |
| `hrd/2024/hrd2024_e01.xlsx` | 28,988 | `43ff8dbc51649dcf0ef6fff029a809c5235613efc50fde35f07c16873f3557dd` |
| `hrd/2024/hrd2024_e02.xlsx` | 28,652 | `578024b66aef0423ff6d94c95d8a7242c31ba668969acd47fda6002971c1066f` |
| `hrd/2024/hrd2024_e05.xlsx` | 22,345 | `27cd69f0da4ac152b34b55669632663ca7b4a5dfb4922217cd440d006fe9d36f` |
| `hrd/2024/hrd2024_e15.xlsx` | 25,246 | `95b8016dab20ba071214ac9cb96e3b16eae10cc9264b22974cbd4cbbfed86fe0` |
| `hrd/2025/hrd2025_e01.xlsx` | 21,818 | `ea465ac3770dc16b5bf2149340e80f3626cc744787155028dd849e37a82e2008` |
| `hrd/2025/hrd2025_e02.xlsx` | 22,641 | `a5f5b9fdf8684b7ff999988d35a5597635486f71c72e7726d2cc91198a2d47dc` |
| `hrd/2025/hrd2025_e05.xlsx` | 16,471 | `6eab878b6e4e385803281ced6f7e1a611d2aa2bd9173933e67316134ee933738` |
| `hrd/2025/hrd2025_e14.xlsx` | 37,507 | `c593cce7ce77fbc062287b0cc5d1ac5d4128876462cb6265788665b215bdbe00` |

## `shuro_retention/`

就労条件総合調査, January 2006-2014 (MHLW)  
Source: https://www.e-stat.go.jp/stat-search/files?toukei=00450099&tstat=000001014004  
15 files, 0.5 MB

> Fetched by `fetch_shuro_retention.py`: who may stay past the mandatory retirement age, by industry.

| File | Bytes | SHA-256 |
|---|---:|---|
| `shuro_retention/2006/shuro2006_t34.xlsx` | 12,532 | `0b77272dfe39bad99e1da9656758762afa1bf2f2d9cd50c068497f1461c65e10` |
| `shuro_retention/2006/shuro2006_t35.xlsx` | 15,077 | `338470e25eed94363012e91f46ee2e4a728fb4490b74c6755fc6bf9494495b1b` |
| `shuro_retention/2006/shuro2006_t36.xlsx` | 11,624 | `5d5ad886807673a20e6c541706d4ad5005858780613286ffbe6de3094b43eac5` |
| `shuro_retention/2006/shuro2006_t38.xls` | 49,152 | `33ce542544234f7d7460446b0d8866995235a01b25c5310b8be404f74677c510` |
| `shuro_retention/2007/shuro2007_t41.xls` | 46,080 | `8930076bbfd5f636319c9ec811b2e52d6b078c14f63cf6271f9df5663d3c6808` |
| `shuro_retention/2008/shuro2008_t24.xls` | 46,592 | `1c0e2c7aa827ea2f345e0dbba227eed6743215d920da798700257a852d81409a` |
| `shuro_retention/2009/shuro2009_t24.xls` | 33,280 | `84fab4c33419af249c40471a29c3edde73a037c60359bd39855626bdc9a0cb5c` |
| `shuro_retention/2010/shuro2010_t24.xls` | 33,280 | `3b5fe4fb6b483ad902808a4a3567bcc8fa9e52363befdaa2a4750d6962d198f6` |
| `shuro_retention/2011/shuro2011_t25.xls` | 39,424 | `cf0e69f707c44d15cee0c5b8aa2f968ea3138ed57a76420eda408d15bb37c023` |
| `shuro_retention/2012/shuro2012_t25.xls` | 28,672 | `f0deebd6ca406d094c10dba4834007a84df0bb37b5b65cc8efb084cd59990b4d` |
| `shuro_retention/2012/shuro2012_t29.xls` | 39,424 | `526d78c03a9cbf8f629180367388eab9a014858f51365cb373a55a3b6a79907a` |
| `shuro_retention/2013/shuro2013_t24.xls` | 36,864 | `b30d69ac91f4d3e025294acacfd54d47039b30879352c07fee8c9e1fed83440c` |
| `shuro_retention/2013/shuro2013_t25.xls` | 34,816 | `363378f8546bde3cc3f483cfeb14a764a3c30b0fa94a202cf3967dd718d2dab2` |
| `shuro_retention/2013/shuro2013_t29.xls` | 39,424 | `2585b50185ed7d4bc929cc7dc49234e4ff5ba9bcf02392e69252df62d7250ccb` |
| `shuro_retention/2014/shuro2014_t22.xls` | 34,816 | `870472bebddf9d8a3fac0c7f263fa2f8bc7d59f84d8c5db34772b7487d077b13` |

## `bsws_industry/`

賃金構造基本統計調査 第1表, 2006-2025 (MHLW)  
Source: https://www.e-stat.go.jp/stat-search/files?toukei=00450091&tstat=000001011429  
20 files, 19.1 MB

> Downloaded from e-Stat (stat_infid in _catalog.json). Check 2 ties each file to the hash recorded at download, through data/metadata_cleaning.csv where its document properties were removed.

| File | Bytes | SHA-256 |
|---|---:|---|
| `bsws_industry/2006/(1-1-1)2006sangyo.xlsx` | 648,372 | `9346716f81887d3e0859f82891389236b5b740d91d71b76b4cddd0f7baff018b` |
| `bsws_industry/2007/(1-1-1)2007sangyo.xlsx` | 647,342 | `6b8f39c3ee253a682ee02b5b38b1f0b5d515d52b8193ee617525d39340027537` |
| `bsws_industry/2008/(1-1-1)2008sangyo.xlsx` | 648,126 | `76be2b50bdf8594d9f36b3ce55aca15b5aaa887b48a6deb43ddbb7416359166c` |
| `bsws_industry/2009/(1-1-1)2009sangyo.xlsx` | 805,973 | `f40ce416a50c682b619c937b4c8c9572582c3d461cf2fb8d2cdb293f4f3c33dd` |
| `bsws_industry/2010/(1-1-1)2010sangyo.xlsx` | 805,537 | `93ff97a87b2f998d6b7ddcbb84a13651b9119acb685ff328a9bb9ebbb62f9e04` |
| `bsws_industry/2011/(1-1-1)2011sangyo.xlsx` | 804,848 | `4a8871dac76a79e15d9c6139b6e79dc44ddb5cbda677859a0025e86f0d6e22b9` |
| `bsws_industry/2012/(1-1-1)2012sangyo.xlsx` | 807,399 | `70526937dcf8de19022cae34736ec19055ccbd99da675b88fdf6a731e461a9f6` |
| `bsws_industry/2013/(1-1-1)2013sangyo.xlsx` | 806,797 | `c3e638b4edcf3411e510117f7dd045fcd6b4f13c199541281daa832b2a17bdec` |
| `bsws_industry/2014/(1-1-1)2014sangyo.xlsx` | 807,773 | `5fced0fcafb4b1de9301d26b3bfe6669d0554c006d0f98845f38c1dea27ce1cd` |
| `bsws_industry/2015/(1-1-1)2015sangyo.xlsx` | 808,778 | `1403116552fb7493bc7bee88fed87bd650d631d8b80bde691b953ba9d09bbe43` |
| `bsws_industry/2016/(1-1-1)2016sangyo.xlsx` | 808,284 | `6d5db997d745b053595ae75eb578c745c7250a3d93bf64c603102f8ec849aa6f` |
| `bsws_industry/2017/(1-1-1)2017sangyo.xlsx` | 807,210 | `8c80a90841685c12fa7ccbd5e561fc94d276c501a46a08f80a71e38105f58f18` |
| `bsws_industry/2018/(1-1-1)2018sangyo.xlsx` | 808,484 | `1b891e883f2f4e05cbb786402b5e4e0c1eedf2d823d278cc82584ce8631c4161` |
| `bsws_industry/2019/(1-1-1)2019sangyo.xlsx` | 808,555 | `70bd6a063e4194a23f0fe6b5c13b728ff27c9f5d23a26ccab33b3ccce47a3f88` |
| `bsws_industry/2020/(1-1-1)aa1n11.xls` | 2,229,760 | `624c761c87dd29e2ab9244054d74bab9b50596b5100f6cb6a63fe9470c93ae0f` |
| `bsws_industry/2021/(1-1-1)aa1n11.xlsx` | 1,219,331 | `79eea134ccce6f02213ec027c282a3d5533e6ee8953768e360035dc407a9e044` |
| `bsws_industry/2022/(1-1-1)aa1n11.xlsx` | 1,182,796 | `71420b196ccf8004908272baf27f44c224f8ad6934175f05cad4b74d787b1106` |
| `bsws_industry/2023/(1-1-1)aa1n11.xlsx` | 1,182,857 | `925ebddafbb889beb4bc22d075a774b9a8903d12f8b917568cb08fb658d22344` |
| `bsws_industry/2024/(1-1-1)aa1n11.xlsx` | 1,188,266 | `9223e24d60e4718d884e37f0f10c5b1fcd6708ee637bd139656c4ab6bd8867cf` |
| `bsws_industry/2025/(1-1-1)aa1n11.xlsx` | 1,249,917 | `e9ea0402142d12bf0649c6bfe31f9386e273b4c83bc77bb20fb8e3be5fffe948` |

## `ipss2023/`

日本の将来推計人口（令和5年推計） 表1-9A and 表1-8(J), 出生中位(死亡中位), 2020-2070 (IPSS)  
Source: https://www.ipss.go.jp/pp-zenkoku/j/zenkoku2023/pp_zenkoku2023.asp  
2 files, 0.0 MB

> Downloaded by hand (URLs in _catalog.json). 1-9A: population by five-year age group. 1-8(J): projected Japanese-national births, the projected entrant cohorts.

| File | Bytes | SHA-256 |
|---|---:|---|
| `ipss2023/1-8(J).xlsx` | 11,403 | `b0d208cdc491d6edd790668e0f00c5348dfc78cac41038ec806bb3a5b1ad1c63` |
| `ipss2023/1-9a.xlsx` | 38,180 | `88774b7e1123d5dc975fd8c42f55bdb10c79a2c917a424fee660e45d22c04641` |

## `ipss_births/`

人口統計資料集2026 表4-1, 性別出生数 1873-2024 (IPSS)  
Source: https://www.ipss.go.jp/syoushika/tohkei/Popular/Popular2026.asp?chap=4  
1 files, 0.0 MB

> Downloaded by hand (URL in _catalog.json): realized Japanese-national births, persons: the realized entrant cohorts.

| File | Bytes | SHA-256 |
|---|---:|---|
| `ipss_births/T04-01.xlsx` | 21,676 | `c4f860c834d55bc07a6f2ce930264315419659bf12346a0a01a8a170fd10f061` |
