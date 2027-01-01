"""ecRad's data files, fetched once on first use of the opt-in ecRad option and pinned by size and sha256.

The files are ecRad 1.8.0's own (github.com/ecmwf-ifs/ecrad at commit 16cdc967, ``data/``): Apache-2.0,
(C) ECMWF (licenses/LICENSE-ecRad-Apache-2.0.txt), and, for ``RADRRTM``/``RADSRTM``, AER's RRTMG tables
under 3-clause BSD (licenses/LICENSE-AER-RRTMG-BSD-3-Clause-ecRad.txt).  WOOF does not ship them: the
first ecRad run fetches the ones it needs into ``$WOOF_ECRAD_DATA`` (default ``~/.woof/ecrad/1.8.0``),
and a file already there is used only if it is the pinned one.  Files are cached under their repository
path with ``/`` spelled ``__`` (``data__RADRRTM``, ``ifsrrtm__rrtm_kgb1.F90``); on a machine without internet
access, copy ecRad 1.8.0's files there under those names.  Besides the data files, the pins cover the
``ifsrrtm`` sources the RRTMG tables are built from (:mod:`woof.core.ecrad_tables`) and those
tools/ecrad_rrtm/transcribe_rrtm.py translates.
"""
from __future__ import annotations

import hashlib
import os
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

COMMIT = "16cdc96755b0c303b7fe8b76b647ee772314e4b6"
URL = f"https://raw.githubusercontent.com/ecmwf-ifs/ecrad/{COMMIT}/{{name}}"
ENV = "WOOF_ECRAD_DATA"
#: repository path -> (bytes, sha256): the data files and the ifsrrtm sources the RRTMG tables are built from
#: (:mod:`woof.core.ecrad_tables`)
FILES = {
    "data/mcica_gamma.nc": (333472, "73aa3d30b17b329d85a6a8585d23c1eef53a468b70f82e9714c8d0dfeaa8ffb4"),
    "data/RADRRTM": (1454208, "3db08be42d38461303ffb85df8d68fb1a1e37475bb25cbea3b87632faea50fc9"),
    "data/RADSRTM": (1332584, "068ab620ee7a42d0a4dc26240a595b96fe40e027b5c612983f58d01dbb8577e7"),
    "data/socrates_droplet_scattering_rrtm.nc": (3900, "c42557dd3188b25254fdbe2da5e05cacdb214bfd0338442a47b0ac5e8a0005df"),
    "data/fu_ice_scattering_rrtm.nc": (3304, "2bdcb1da96015f41c13d50c4fec0740a35eda2fae5b52520043302e4629eb850"),
    "ifsrrtm/parrrtm.F90": (4132, "65f380d5c44f8551d50b6e7c9a09907ccf529bace12f8f4512cb3856ab9474af"),
    "ifsrrtm/parsrtm.F90": (5158, "a775c0a77c1fdfa2a061b7f742e5e76e3afab633608aff198edb1ed2e1f880c9"),
    "ifsrrtm/yoerrtm.F90": (3097, "b0f49d155d715033c21bc7300c1a3fd865e8c4eee9b8353d73de03bf0cd59306"),
    "ifsrrtm/yoesrtm.F90": (1815, "b15a2a7ff8783a89947c41d8a69b3af0cc567ecc20aa1943694f82fd74dc690f"),
    "ifsrrtm/yoerrtwn.F90": (1008, "2e769284b2a1c9c7eaea548aaf725cdac36b217caf897ed91bf4af285e97b074"),
    "ifsrrtm/yoerrtrf.F90": (861, "91fe9a405a2cedb979e3114dd62499a3785fea4d1116eed7f4b23f2159754e36"),
    "ifsrrtm/yoerrtftr.F90": (1214, "6e582456bbab9f720f44f89fa9ff172c8862ac0ef8b26bbba3d87c4affe29b3d"),
    "ifsrrtm/yoerrtrwt.F90": (985, "c2bfe095fe247b0585a3f0499322b73c73b45bfc7808ae516bf0fa597d8c0dc1"),
    "ifsrrtm/yoesrtwn.F90": (2297, "d14f26c939c5e5df205630c4c97ddf9e76b0634f3ef20221a19457df2765df40"),
    "ifsrrtm/yoerrto1.F90": (1270, "cd4da224c5fff9946273c5ca779676812881dbdb8799fc9b0ac53df7c5a41375"),
    "ifsrrtm/yoerrto2.F90": (1335, "a376f690ddb620640602f0fec78710136d4d3e1922803a0595aeafe28ed45e9c"),
    "ifsrrtm/yoerrto3.F90": (1423, "9075db49c96347583d024bf9c554c530538766584f4b1cae7e13f23683c05b72"),
    "ifsrrtm/yoerrto4.F90": (1191, "2c1cc0b8214f656b8f13d12db23201892051308533411ed7b86df3fd9b2fb335"),
    "ifsrrtm/yoerrto5.F90": (1288, "61e73cddcb5c9b0d93651b7d31d35f3aacdb76705af79f2255a252ddaf615a2d"),
    "ifsrrtm/yoerrto6.F90": (1182, "32c33722524d15cb2db1a7c42022c6271a3d975f2cebf3bf7c1deac25f89175f"),
    "ifsrrtm/yoerrto7.F90": (1275, "2fdae19c4f20c355bc980b48bf1c9bc6fc10a07fba72f6226e4565fe53762c39"),
    "ifsrrtm/yoerrto8.F90": (1625, "6c8f9414c7034c14588d8839e52a70d040bfa67712d7fa1ea4e6e0666396e32b"),
    "ifsrrtm/yoerrto9.F90": (1413, "903e40f54cb6030593cee9215721c07d56cb11f36cbaa8fc518d855f50fb6e65"),
    "ifsrrtm/yoerrto10.F90": (1206, "75861cf1553ff067baf6f988b5bac2af56fd7614843ae1a9ebad0d94942ba517"),
    "ifsrrtm/yoerrto11.F90": (1300, "b4ef0428e8b0badba2cbb20108a88213076911ee1d7814dbd3e181477f27a06b"),
    "ifsrrtm/yoerrto12.F90": (1080, "10ab5901f445f1b0e94c8436d9da0ef0a71c13ac8af6b3246848d8612089eb76"),
    "ifsrrtm/yoerrto13.F90": (1241, "3649233f0a0600e1284bb74f33be95311206ef657d767773afb06a323f0019db"),
    "ifsrrtm/yoerrto14.F90": (1228, "be844681350f74fc9afdbf99095d51f33058320bcae7f81924f2ca23dab7c1c3"),
    "ifsrrtm/yoerrto15.F90": (1208, "88643c30d25c7c83a27c90d7b3c6949da39c42cbebefc8fd86131c666fddd497"),
    "ifsrrtm/yoerrto16.F90": (1275, "93ffb290ed6b433fe9d5e8e22d72f71d276d49684da1d19955c56b399fe15429"),
    "ifsrrtm/yoerrta1.F90": (1929, "1d1723e9de33ad1f8716938275714a8ec57328ea6fec15f32340510c90691f51"),
    "ifsrrtm/yoerrta2.F90": (2121, "2bf69f565e51b3ebcdaed73d01df4b5045a59ad01d6299c9a39262868a419722"),
    "ifsrrtm/yoerrta3.F90": (2291, "430be0da4937ea0e681b7188c1b8800d4285e7081b08612f564bce0a6423a094"),
    "ifsrrtm/yoerrta4.F90": (1956, "9b125bd49e6afb8aeeb767e2ca86594016e5afd0a487a688f3e41d414bb724e7"),
    "ifsrrtm/yoerrta5.F90": (2103, "acd1c743e6c16fed045914067ed6d5af61486de3449dd1a15a8b6ec35fc8c3bb"),
    "ifsrrtm/yoerrta6.F90": (1677, "7136eb95a0dfd889629d8fbea6b90b6a341a477842e9561cf3144b0d5163991a"),
    "ifsrrtm/yoerrta7.F90": (2085, "2da8f403cf7d1fa316b8cb801dc8ed8aaf419d838532505d4739b4942e5f45fa"),
    "ifsrrtm/yoerrta8.F90": (3014, "31df60e348c7cc6b5a1f099792367891d851a94f124375c9184436fd50cbd3c2"),
    "ifsrrtm/yoerrta9.F90": (2259, "a48b24f66d9adbfbe3bb9c8d2ca60d3ec893305ad3d27d2efa95f58f813f70be"),
    "ifsrrtm/yoerrta10.F90": (1789, "0c2f06e587b1083f632816e5d639d304de1f737446be8086c59096d955f039fe"),
    "ifsrrtm/yoerrta11.F90": (1882, "f68a403f91f102bb354131bb6bba9ccc28013d0e5b7e2d5e325b2e7d0e15d92e"),
    "ifsrrtm/yoerrta12.F90": (1572, "e012f9baa7c4fa969488d051d5270d1e83b4e7fe1104e8a5093e1e526a7effad"),
    "ifsrrtm/yoerrta13.F90": (1702, "8027a31a273f183bee84f15ef45a5d8261587d6df4942a9807cc5f6d7a3eccb7"),
    "ifsrrtm/yoerrta14.F90": (1855, "fb11c77f46e05cb2df3bb69073528fcc79fce70ab96853dd5c06906f06a91b8f"),
    "ifsrrtm/yoerrta15.F90": (1675, "1af50308fd9c849849d8a2ead03b1a65e5ed1c69d1367424440542180e4ad33a"),
    "ifsrrtm/yoerrta16.F90": (1734, "798c65acd9d11712d8436e9b6a538e9ec095868df9c1e20995170eeea40317da"),
    "ifsrrtm/yoesrta16.F90": (2306, "95729fbfc59f35cc5876286817a8efc715cea94910b028bc07a826fcc9d199c0"),
    "ifsrrtm/yoesrta17.F90": (2331, "a325e0d59a72a7e3e79744f0180a8469c5e8d8daa2e99e094a88729ec9566d3f"),
    "ifsrrtm/yoesrta18.F90": (2312, "2e7d7b049508841f2944a3886904017d93d0689cc1c5411fca1386e1565356f8"),
    "ifsrrtm/yoesrta19.F90": (2300, "2c16d88ef47620d30727714013eb48e036d04cd79e65dae6e94bdb34ee6450ab"),
    "ifsrrtm/yoesrta20.F90": (2274, "e597c297761518cd09065ffb28928c463b46bd611e9b0a326e916e2d2a2db05e"),
    "ifsrrtm/yoesrta21.F90": (2328, "139196f0bb535706a56336db14d1e48c7436f0db0bcf4dce23ba17ac980d5bcc"),
    "ifsrrtm/yoesrta22.F90": (2299, "315d4776c9e73c2ee3ec97c7bfaf11bd607b084e21bcaece3fec202c978ed632"),
    "ifsrrtm/yoesrta23.F90": (1993, "7b2d575327f6f21e49fd3c64addda7a70b129212de42c77c51b35e0287d98fd0"),
    "ifsrrtm/yoesrta24.F90": (2883, "7b17cbe4809a9b6fdc5fe5eab680f0556a57a46c00bf365389ae6d0b22d9186d"),
    "ifsrrtm/yoesrta25.F90": (1894, "ddc22877e63c764fc6ab4fdf812b007f86c77b8c4d4c04b7508fab7d83263089"),
    "ifsrrtm/yoesrta26.F90": (1167, "aa7a67f92e2e0ec2968aaeb1c2edb0ba95a38045f650286d6fd3965c5a03bd1d"),
    "ifsrrtm/yoesrta27.F90": (1983, "c5feff3c0bc054f248a262aae1e87d717530ec5c4f4160bb95f464976bb01884"),
    "ifsrrtm/yoesrta28.F90": (1978, "284e2e11227ec482907941b549a412c6530cffc189f8af436444e3a268c350d9"),
    "ifsrrtm/yoesrta29.F90": (2421, "35dedf5338f7d563026de2c2a6a605bf6a5d21fc4ce68062ac34a35df02c3c91"),
    "ifsrrtm/surrtpk.F90": (54918, "221b79e5cd61e6e03e19c3d51481176c21ee5c4590892f36279f1b2f07ff6eb6"),
    "ifsrrtm/surrtrf.F90": (12553, "dbb606b83beab0acd9876e33bb8a6c199302eb9fda4243b61d94dc14524763b7"),
    "ifsrrtm/surrtftr.F90": (12170, "17fd285aa2bd4454d55447c599e0451c789ebc3fd15201b3d5d091b6eecfd47b"),
    "ifsrrtm/susrtm.F90": (18202, "9720f6207981503db57097a3433ed5330e79d88f700cd2162c5c9b52580ae4ca"),
    "ifsrrtm/rrtm_kgb1.F90": (23027, "36faa06682e2672a86599b158d4be93ac2a9d0da3502d1f2df3857696a409170"),
    "ifsrrtm/rrtm_kgb2.F90": (10111, "963cdd0c9cc1327ca88e7bc324fee43fea6c83254b072b129772ea34bc5dbaaf"),
    "ifsrrtm/rrtm_kgb3.F90": (106877, "bb0436a1b54084965c50c923538ff718f99d542aa64168ea298a1467198c2090"),
    "ifsrrtm/rrtm_kgb4.F90": (14266, "5d333a2a6386c2b7231e07827807cefa21b7e168a9ab58822882c49e3f6223a7"),
    "ifsrrtm/rrtm_kgb5.F90": (73652, "bb980c1681005ddda729bce7887040ca5b95a01c44b7c1dc394e69e6511d14ad"),
    "ifsrrtm/rrtm_kgb6.F90": (15778, "0d0da5348f80ed2982f2b600ef237775ee786cc988c251507434568441d84f33"),
    "ifsrrtm/rrtm_kgb7.F90": (78516, "7c0b3913b18bd14f5b5d0b86a5ba6d42f83a94ad2a22400b02c8933601fdfcfc"),
    "ifsrrtm/rrtm_kgb8.F90": (44407, "173ee79ea68760e8efcd8a700778d34bf5193cc4b0704a85a8ac11a8eae61aae"),
    "ifsrrtm/rrtm_kgb9.F90": (78864, "cf298858f4682622ad2a442dfea17101897703e3e9fb8ed5560a4d193eff00d4"),
    "ifsrrtm/rrtm_kgb10.F90": (9599, "12747fab49ce9ee74e15702a02029d1df323cf021aa4c3c89f0ed8f59e833b77"),
    "ifsrrtm/rrtm_kgb11.F90": (23294, "2c0917f362408ed638ac981ea0248141e82fae9b43ca915180c12e45a56029d3"),
    "ifsrrtm/rrtm_kgb12.F90": (11043, "1f089c55dc099e158a07d935561c1528c6e23f5961d6d56226910005ad2849c5"),
    "ifsrrtm/rrtm_kgb13.F90": (136561, "328fcc4e5173d329e68cc7ac916de067e15ce5ee7be92b6a07643c96a804f423"),
    "ifsrrtm/rrtm_kgb14.F90": (9623, "00e4c317a9bd8e5bc6ccd078b9e8e1c22777ef679e925404c365c51fec3b6f1d"),
    "ifsrrtm/rrtm_kgb15.F90": (70732, "24db04d3cb0eb0bb7a3f286c85a53de7fad92ad08e2acb60b5652d4e97aa20cd"),
    "ifsrrtm/rrtm_kgb16.F90": (12522, "81d642514e4a7f74e05988e43554a3224d4acdfde3d199eff4ddb18f8c5b216b"),
    "ifsrrtm/srtm_kgb16.F90": (9835, "ff2d90a2cb6d983f0565b687b47193c051413e8d3e3023a38ab5e061dae5ad69"),
    "ifsrrtm/srtm_kgb17.F90": (11033, "2cc18384f9762ba49adc60bde2c5bfdd911f60885ee7af0cf2be90c67445d0d6"),
    "ifsrrtm/srtm_kgb18.F90": (12090, "2485da51b7a661e94039458b2bcc10b935d007f6f2a950124b1711ea8815823d"),
    "ifsrrtm/srtm_kgb19.F90": (12090, "0a5506e289acb61c4178bf434f7bb19c87e199784dbfc965e870c9676fe26802"),
    "ifsrrtm/srtm_kgb20.F90": (10022, "d86d6388787428de692b9af1930ee1cbd2c1e0e8b295e3925b5f842a10766f5d"),
    "ifsrrtm/srtm_kgb21.F90": (12164, "fdad0c0808d78267d9b609760ebc5f5f133092c6fea7b953cfaab90be22eca44"),
    "ifsrrtm/srtm_kgb22.F90": (11993, "5101086bbfd8350c4dd1e999b6504755888e7336709d3dc08bdb62c0005b1b71"),
    "ifsrrtm/srtm_kgb23.F90": (8643, "09514ff1efb5e6a741558af23903db2c8337e43a4fe9a803c3446b8e83d89675"),
    "ifsrrtm/srtm_kgb24.F90": (15338, "4102cb8f89b18cf61e239e190eb8b11991009fcf37631748d88bd3d8e8a97968"),
    "ifsrrtm/srtm_kgb25.F90": (3980, "1a62e87395609cab5aa05623a9c0f1d4fb90d406373eda07ab3cbe7fee7bc1b5"),
    "ifsrrtm/srtm_kgb26.F90": (1504, "40a11a1fc66e29c6da3fe94b486ede5eff9316fe08eb69e4436cea8f1f5992d0"),
    "ifsrrtm/srtm_kgb27.F90": (4910, "f62df53ab7e1a7b9bdc133765b2df922291f08c08e0c6442ba66c2b92e1e02ac"),
    "ifsrrtm/srtm_kgb28.F90": (5597, "b0c69f319e598a9a8ec2155371a20541f409922bed0cad29d04b90da268f8874"),
    "ifsrrtm/srtm_kgb29.F90": (10466, "40502223682358c3e710299ab7fe1095efdead8ec14dc8f34ed1cd9e223d8480"),
    "ifsrrtm/rrtm_cmbgb1.F90": (3272, "ac122db842966f0770441c94a1eb1210bc50b005b4975db7b24930ffd99a665b"),
    "ifsrrtm/rrtm_cmbgb2.F90": (2657, "0c2656e46cd8536c82201af7a0830bca736ed1d43259332b2758852bb57227be"),
    "ifsrrtm/rrtm_cmbgb3.F90": (3652, "c88d9ff12b351e17ffc126591d55a7913e8502bc12203872a4132d091f0a5ebd"),
    "ifsrrtm/rrtm_cmbgb4.F90": (2543, "b63369e4580f4e6508f69ecfe20276f9e66e794de4a4eee75463b409ad086e2a"),
    "ifsrrtm/rrtm_cmbgb5.F90": (3225, "29b83266d6e914dd5a738d9b9923bd16181b33fea26a88faa282bbf03fa333bc"),
    "ifsrrtm/rrtm_cmbgb6.F90": (2554, "6533d85ad8d50d8243deb328529bd69acbf4bc4acb186e42a6f7e64f8779bd55"),
    "ifsrrtm/rrtm_cmbgb7.F90": (3296, "566244d18abd6339581a4419697c06ebfd32f749a03cbb1f6a9e44a7e20ca724"),
    "ifsrrtm/rrtm_cmbgb8.F90": (3320, "4b2ec86bb1e496c1a5852365e57760160e713b366b4f05d0a83acdd10cd479b3"),
    "ifsrrtm/rrtm_cmbgb9.F90": (3417, "4dd9f8cbaccb75bfcc4b790c9041d93c48ab3f06c9b9ed3c0bd2baf47f3d6f2a"),
    "ifsrrtm/rrtm_cmbgb10.F90": (2500, "c9453f89f8a80184d21e0029ea6e503c4a291466ec2d12a01b04e502209d21db"),
    "ifsrrtm/rrtm_cmbgb11.F90": (3070, "56b7a2da8b027a420e879d81670e8e29da9c81bc60b8c091594863eb95480a18"),
    "ifsrrtm/rrtm_cmbgb12.F90": (1982, "0104fd7bdc19a01c6833b315fab00241a60413f2b92b98af188103cc85c26228"),
    "ifsrrtm/rrtm_cmbgb13.F90": (3087, "8b59a2e4f3079dba242801b4b92c75911f4bd3f42fde73600a4b671183f77d19"),
    "ifsrrtm/rrtm_cmbgb14.F90": (2293, "fe09d1296019d02bc93441ab5bdd9f8ce4c5f7e97ec38323eb0c90603945a7b0"),
    "ifsrrtm/rrtm_cmbgb15.F90": (2415, "19b4e055df657b94ce8a8ea976881f84cf12091ca6d5097bb6dd6f41db0432e1"),
    "ifsrrtm/rrtm_cmbgb16.F90": (2560, "9768ddc58c72412d0df37138dc5a407462775972f31a2b02b9b720a432460064"),
    "ifsrrtm/srtm_cmbgb16.F90": (2647, "7dd0c9838e16bb1384374333c13dba73b323ba175144e1c19520c8c9c9229c98"),
    "ifsrrtm/srtm_cmbgb17.F90": (2188, "39f3d073e8aa960a9db569b7e3a257bccb4240f1676476cf3597516ca6ef514b"),
    "ifsrrtm/srtm_cmbgb18.F90": (2134, "5910370147e84d66caa8ebdd67fa209ed259eac432c44f5b72725d33a4028899"),
    "ifsrrtm/srtm_cmbgb19.F90": (2134, "f6fd6dd2a3566091e99b79ea1dcf5ce9332a94e4b68be9c200999cdb0775f4f2"),
    "ifsrrtm/srtm_cmbgb20.F90": (2135, "23b04e8f8595878cddcd199672fa28e4f2c4005b7248f82fd3b98286e7d2d329"),
    "ifsrrtm/srtm_cmbgb21.F90": (2188, "e0983bcdfb36b4fa6044b83f2b4f743ca04259e5d3eb09ea3114933a9c74f909"),
    "ifsrrtm/srtm_cmbgb22.F90": (2132, "31de31418481b9ac6a608524e7f475e244a3316660ab8e8e023675523b00a83c"),
    "ifsrrtm/srtm_cmbgb23.F90": (1883, "0da595aa6c777a6a2eaf65608a69ac840e45cdb71de01ac0eb1b6d9f52e58072"),
    "ifsrrtm/srtm_cmbgb24.F90": (2734, "ba5421ca8bf143d4d56c70fdf068b87ee297b9460790bc2afa64cad6638532e2"),
    "ifsrrtm/srtm_cmbgb25.F90": (1631, "28f4553cb0b6f69e2b7736ee62b17d6db7b4700993d7745f8bd3dbac4144582b"),
    "ifsrrtm/srtm_cmbgb26.F90": (1119, "01cda31d105429ab9b6d6de24f7736db7deff6b2c359f42e7ea67c0e39964257"),
    "ifsrrtm/srtm_cmbgb27.F90": (1653, "ad4681cc74c639f3fc16db4bd1077257fb25b6ba5c9f64cb193d3222b863c8e9"),
    "ifsrrtm/srtm_cmbgb28.F90": (1711, "98410d1596183856be9c9f137cc1280c7849d4dae42f3664d69285aeea3a46b1"),
    "ifsrrtm/srtm_cmbgb29.F90": (2312, "2a11022fbcb43dc402b94f39731265e50175926a709bb79fdd7f8e51ab44830a"),
    "ifsaux/yomcst_ecrad.F90": (3047, "b20dc46495c96a435c277ddf84afa451d66f9a87691a4d99604c8fd518d5d88e"),
    "ifsaux/yomdyncore.F90": (603, "b4aba7d2805d62e45dfd4c3e184cacf4e762d0bbcbfba3e2c93c74e0a89e13cd"),
    "ifsrrtm/rrtm_prepare_gases.F90": (8934, "183a8cb1c5db65844e9579f8a028d0445872d682a30a7e3ffd7d1c66c5e16dcb"),
    "ifsrrtm/rrtm_setcoef_140gp.F90": (13875, "b711a45f809cc5f10c3ea60645bc2e826e8a9875d5e79d5093d15860f63534cf"),
    "ifsrrtm/rrtm_gas_optical_depth.F90": (9586, "d1be038e618ad79240f5b27439e6beb7e0b68b29111c2afb490e01a112ebfb00"),
    "ifsrrtm/srtm_setcoef.F90": (8706, "a0c7683a233f103d61453f1ce958c9fc78487786bfd39674ed9cc3a0bbb3d513"),
    "ifsrrtm/srtm_gas_optical_depth.F90": (10591, "7de76b8b60354834fb97a66fb8e06b8aede84f8fc492b32cc0a6ad08fd81c872"),
    "ifsrrtm/rrtm_taumol1.F90": (15719, "b49ffaaafb44b39c75faaae2592a46b8c21e3890e828de1b3e8c8a410481c1e8"),
    "ifsrrtm/rrtm_taumol2.F90": (5464, "5b49d7eb910daf04f9dcb24656deac2700b8bd192bfd9cf7933d2a9d68a022fc"),
    "ifsrrtm/rrtm_taumol3.F90": (17124, "a6aa6b731ff1fd66978d7853c368d9e750bd35dea4c77a8563fe28727d591075"),
    "ifsrrtm/rrtm_taumol4.F90": (13725, "17a784664cd4e427e4e50a5422c796f843fe08af28b3d6eb1061438a8d0b7d72"),
    "ifsrrtm/rrtm_taumol5.F90": (14779, "910584eae06befbd0970c7330cf24912c53c71d42e34e83fa448dbfd891b18aa"),
    "ifsrrtm/rrtm_taumol6.F90": (6125, "31522afd8d569500ba61121154bf365df4fae211fffb906228ef4b9a36078f73"),
    "ifsrrtm/rrtm_taumol7.F90": (15328, "bac34b2b79e455d762b8c579baf6e4225e0dc677bbad67ea4e08cdaf012c5ba5"),
    "ifsrrtm/rrtm_taumol8.F90": (8300, "3541d196c77d943c11237aac06dd219c9d3d786156d627b8a5cfdab8faec6ea8"),
    "ifsrrtm/rrtm_taumol9.F90": (14487, "5f1ef5cd3357737c5f93455e14a1ae458e2c51bebf78813be5719410463e6c21"),
    "ifsrrtm/rrtm_taumol10.F90": (4855, "226e29e8dd354137bddf2080b9da66a9a11b34246193c7b55d95c2a456a590fe"),
    "ifsrrtm/rrtm_taumol11.F90": (6200, "644ea244ec2f9a3fbb535ab33ce2e9ea167168658260d88685643ab345dba8a4"),
    "ifsrrtm/rrtm_taumol12.F90": (11034, "d8b2183915ba234a6716b77918c62d920b897d4ef2339c32dfd075d8119354be"),
    "ifsrrtm/rrtm_taumol13.F90": (14467, "a408a00871b781918ac4b8dbd56c8b88a01a156bc6073a70d59ba50e7e91309e"),
    "ifsrrtm/rrtm_taumol14.F90": (4804, "634d890dac0fc6f1b0ce1e7b64a5979e75812a6a0312c52fa5378c080350df57"),
    "ifsrrtm/rrtm_taumol15.F90": (12251, "426e247f2d888c3567396af9a9cb1fe0b2d819b89319c859cd4cc6381bb47679"),
    "ifsrrtm/rrtm_taumol16.F90": (10914, "9da27e1e9e6e9d0b65cd148026a30b4d039592712d68d54782156ca287ffd32f"),
    "ifsrrtm/srtm_taumol16.F90": (7933, "60feceab64e7f1c76e914ddf322f7847d70e23d5b39335faa22922daaa2a727d"),
    "ifsrrtm/srtm_taumol17.F90": (8628, "648256f51886ca817da2eef73d8d0364c3607f030121017396ec9f3c9c013250"),
    "ifsrrtm/srtm_taumol18.F90": (7435, "458e49eeeeb0731eb0f611ceb25ffdc769eac51485d5af079d874a249436e509"),
    "ifsrrtm/srtm_taumol19.F90": (7455, "d142c9b83d9181ef03e619227692d3be5b97bd42260aa106abbb0c3f489c293f"),
    "ifsrrtm/srtm_taumol20.F90": (5953, "2cf19517fc238b99012b159e5b4a5db4e501ad0ddce5309e9dc2d55517d74a67"),
    "ifsrrtm/srtm_taumol21.F90": (9125, "87181818abe73d67f53d8ea7a676d7e2f74e24d718aa00ccb84667b56d117c26"),
    "ifsrrtm/srtm_taumol22.F90": (7932, "849bdd45827c31fcd073c903aedc59842a7ab145a1c4561fab34596330aa32dc"),
    "ifsrrtm/srtm_taumol23.F90": (5166, "51ce619c82ef0f67732beaf735b328edcca42956b978fa94e3394e3078431b8b"),
    "ifsrrtm/srtm_taumol24.F90": (7721, "1c5f07ac6449cc9f4941c1b1a4b881642ca879ad34ce6d8db55a3b38b6ad6a7b"),
    "ifsrrtm/srtm_taumol25.F90": (4511, "bee0677659dc66fa3d1c3dcf148ebaab8050fb1d34b710699a7ce696dd72ef73"),
    "ifsrrtm/srtm_taumol26.F90": (3014, "d76aa96766cd8af0e1598bdcf8559d04604bf4cfc26bf4358efd2c581d4ce4fe"),
    "ifsrrtm/srtm_taumol27.F90": (4585, "ce76c1d066593776bb884ef09acd56c4b98ffd2a98b0cfc0552b563fe96b000b"),
    "ifsrrtm/srtm_taumol28.F90": (8149, "a7aaf6ad8c77db2aee9d1cb9d5c19e6fcff0fa1d6d1bdce0cd7fa9e403b8beb8"),
    "ifsrrtm/srtm_taumol29.F90": (5658, "f2c028fb0f8f746810526782ed580b0dc6395183c4ddc6b803346cb6ef49e9a8"),
}


def data_dir() -> Path:
    root = os.environ.get(ENV)
    return Path(root) if root else Path.home() / ".woof" / "ecrad" / "1.8.0"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _check(p: Path, name: str):
    size, sha = FILES[name]
    if p.stat().st_size != size or _sha256(p) != sha:
        raise ValueError(f"{p} is not ecRad 1.8.0's {name} (size {size}, sha256 {sha}); refusing a different "
                         "file under its name")


def is_cached(name: str) -> bool:
    if "/" not in name:
        name = f"data/{name}"
    return (data_dir() / name.replace("/", "__")).is_file()


def path(name: str, *, download=None) -> Path:
    """The pinned file, fetched into :func:`data_dir` if it is not there yet."""
    if "/" not in name:
        name = f"data/{name}"
    if name not in FILES:
        raise KeyError(f"{name} is not one of the ecRad data files WOOF uses: {sorted(FILES)}")
    d = data_dir()
    p = d / name.replace("/", "__")
    if not p.is_file():
        d.mkdir(parents=True, exist_ok=True)
        if download is None:
            from woof.fetch_routes import _download_object
            download = lambda url, dest, size: _download_object(url, dest, magic="")
        url = URL.format(name=name)
        with tempfile.TemporaryDirectory(dir=d) as scratch:
            staged = Path(scratch) / p.name
            try:
                download(url, staged, FILES[name][0])
            except Exception as error:
                raise ValueError(f"ecRad: cannot fetch {name} from {url} ({error}); place ecRad 1.8.0's "
                                 f"{name} at {p} (or point ${ENV} at a directory holding it)") from error
            _check(staged, name)
            staged.replace(p)
    _check(p, name)
    return p


@lru_cache(maxsize=None)
def pdf_sampler(name: str = "mcica_gamma.nc") -> dict:
    """``radiation_pdf_sampler``'s table: ``val`` (nfsd, ncdf) binary64, ``fsd1`` and ``inv_fsd_interval``."""
    import netCDF4
    with netCDF4.Dataset(path(name)) as f:
        fsd = np.asarray(f.variables["fsd"][:], dtype=np.float64)
        val = np.ascontiguousarray(np.asarray(f.variables["x"][:], dtype=np.float64))
    if val.shape != (fsd.size, val.shape[1]):
        raise ValueError(f"{name}: x is {val.shape}, expected (fsd, cdf)")
    return {"val": val, "ncdf": int(val.shape[1]), "nfsd": int(val.shape[0]), "fsd1": float(fsd[0]),
            "inv_fsd_interval": 1.0 / (fsd[1] - fsd[0])}
