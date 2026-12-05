"""Legacy byte identity of the MJCF builder (ADR-0021 D-1 / D-3 "Legacy byte identity", P6-A2).

The pins below were captured from the UNMODIFIED builder (source equal to commit ``b635854``,
2026-12-05, before any P6-A2 edit) with ``build_scene(robot, SceneParams(...))`` over the grid
both robots x both template shapes x every ``CtrlMode`` x every lighting preset x object mass
{0.05, 1.2} kg x surface friction {0.3, 1.4}. ``build_scene`` without a scenario layout must
reproduce every ``mjcf_sha256`` (= byte-identical ``xml_text``) and, through
:data:`AGGREGATE_SHA256`, every full :class:`BuiltScene` dump (identity, ``AppliedParams``, sensor
layout, cameras). Never re-pin these values to make a change pass: a difference means the legacy
corpora (``bench-*``) would no longer reproduce.
"""

from __future__ import annotations

import hashlib
import itertools
from typing import Final

import pytest

from robosearch.schemas.episode import CtrlMode
from robosearch.sim._mjcf.lighting import LIGHTING_PRESETS
from robosearch.sim.mjcf_builder import CameraConfig, SceneParams, build_scene

ROBOTS: Final = ("franka_panda", "ur5e_2f85")
SHAPES: Final = ("box", "cylinder")
MODES: Final = ("position", "velocity", "torque", "impedance")
LIGHTS: Final = ("bright", "cool", "default", "dim", "warm")
MASSES_KG: Final = (0.05, 1.2)
FRICTIONS: Final = (0.3, 1.4)

AGGREGATE_SHA256: Final = "9097cca0e742dbeee4af3f176adb82a0887cdd4417bbe7cacd688e68ea65c7a4"
"""sha256 over ``key + NUL + BuiltScene.model_dump_json() + LF`` for every grid point in order."""

DEFAULT_SCENE_SHA256: Final[dict[str, str]] = {
    "franka_panda": "19408ca8d96d9a6c56016fb11fe19358c0f16bd0b8019b5410216d2144a6f70a",
    "ur5e_2f85": "2ec4220f62adcd186931f09fc51f76fd04f4beb05157c7e4700c7251d65db768",
}
"""``build_scene(robot)`` (all defaults)."""

CUSTOM_CAMERA_SHA256: Final[dict[str, str]] = {
    "franka_panda": "c9e20a1b5f3136d7f3df43b2101092b34addc4b6c844bf0d7628f9b0e409ec03",
    "ur5e_2f85": "f618033d514699ca1559d3cb4ca2c116d9ec824229f31de9c1ace23fc20ff33c",
}
"""``wrist_cam`` 640x480 fovy 58, ``third_person_cam`` 1280x720 (default parameters)."""

ASSET_MANIFEST_SHA256: Final[dict[str, str]] = {
    "franka_panda": "f027077f71156f59f905b679aac1400042bad72759ca52b691a4aada58784b16",
    "ur5e_2f85": "113e2dc2e4c70018432b6540b27cfa3d6cff15342755d2fc14f914d1144de074",
}

# one "key=sha256" per line; key: robot|shape|ctrl_mode|lighting_preset|mass_kg|friction
_PINS_TEXT: Final = """
franka_panda|box|impedance|bright|0.05|0.3=1c5407f90d6507455cf2904aa4319b5fe91ecdb2dae8b0dd6b67c7ab97de3dc7
franka_panda|box|impedance|bright|0.05|1.4=ef132624003f4902f8f8fb6fcee28464c3e2ed8fa8ab6ce1b7d31a8c7667f45f
franka_panda|box|impedance|bright|1.2|0.3=49de672f55cb6b89fa8ecd337c8eeab1694b5786d44ab5798de5d866574fc3df
franka_panda|box|impedance|bright|1.2|1.4=8032d5b32190aaf4d35246888adcdc9b5b786136ae9dfa73ef454d25bc6fb8a6
franka_panda|box|impedance|cool|0.05|0.3=d115719b0db68f88990f3b3e8ba48d6b025d5aeb6bc747d00dda8804084d102b
franka_panda|box|impedance|cool|0.05|1.4=8c44b95165143c231838c92b42f7ed5ac9d4d7ef67a5585ec2fca5c4d5450a84
franka_panda|box|impedance|cool|1.2|0.3=1de3fbe16d03384e75785ca74dcc5b7aea32d0e205c23b46ac7429290182fd0e
franka_panda|box|impedance|cool|1.2|1.4=681845f80d5c86abdd465abf26afa7a8d0b0749a47b438922774d55e3a70fc14
franka_panda|box|impedance|default|0.05|0.3=29992b46b083a09780b6a7428e8de9714de0857decc9dda13a198a08779a93d5
franka_panda|box|impedance|default|0.05|1.4=afb4f3d2d85a20d2cb4c6750b196bb528550995bb8354df42867bae4bdc4ad74
franka_panda|box|impedance|default|1.2|0.3=350c35349e540c68e99e7d0d6e7c0bf5c2cd7a8361d32f7da2ff576273ac6783
franka_panda|box|impedance|default|1.2|1.4=5d7827933a37447044f0fc1dfcfb5cf57b8c3d86b31e833b4e40634d26081acd
franka_panda|box|impedance|dim|0.05|0.3=7c061d45ef3457c7f606bc123668254d2fb09033693e08125a504c23463a7d5c
franka_panda|box|impedance|dim|0.05|1.4=aa072c85a408e53983e8bdc1d289ae30e9d446eb8a7b716810dc256cfea9c72f
franka_panda|box|impedance|dim|1.2|0.3=06cfdd51b425d8dae67afcf0ff83d89b2dd1f6c0c60b49e21cb6bc0bd74ac46d
franka_panda|box|impedance|dim|1.2|1.4=4733baaa84e61ae3b9be15d00f39c4bb7843991b6fcd4a22b32c185cdb96f6d6
franka_panda|box|impedance|warm|0.05|0.3=ea2b70c75947155b1b6b6275e1dc6bc5a877745559bbda819b93433ff37ec807
franka_panda|box|impedance|warm|0.05|1.4=59cef1123fd7fb5fa3dea9d28342ec2698516b45778f778b8e1a456eb4a798c7
franka_panda|box|impedance|warm|1.2|0.3=075d74567f4adc96108744c4b9cab91ba4bcbcd1b66944dc9f9364301957e6c4
franka_panda|box|impedance|warm|1.2|1.4=1a08fea2b024475f94f2186f6112216a5a52e46cba1be6d8f10ad8069abe1599
franka_panda|box|position|bright|0.05|0.3=d0f0e7462de3445755ae93c4f3318433ba84b41cb3bf6f6195e8da2c2d0aff07
franka_panda|box|position|bright|0.05|1.4=213ae2abaf2d407f6e6302d9f2bde08ab641bba9cf5e74568b1bd83c04e0e771
franka_panda|box|position|bright|1.2|0.3=0628fcc52bfc8268b5269fc42a54fb2d959fa746b4433f2f4f3f6a527a00e6fd
franka_panda|box|position|bright|1.2|1.4=12854f2d4f64703e5ff6ca4641e5e2e602b01b83c37867f26d0ab435143a93cf
franka_panda|box|position|cool|0.05|0.3=a67405785ed1a12e48a428477483d1080ea86b17dbd365c9384d96f49d04786b
franka_panda|box|position|cool|0.05|1.4=c7df80eebd4d128809158f8e9563bb741f906111c51f3ed42cf423dd22e1b2fb
franka_panda|box|position|cool|1.2|0.3=4ac2b24019600e4071fbe94a477499204118b9eb86f20b19f7f5dbe84804e76a
franka_panda|box|position|cool|1.2|1.4=e85555841dae8d9fc305ab2b80bbc8d57339c891f8d9b7e876f31374c353ea43
franka_panda|box|position|default|0.05|0.3=c4874ab95e837b2c17962235114b8f445646b41e619923666f26b5928fbe9f84
franka_panda|box|position|default|0.05|1.4=e19c9b2a5a27c0332320e9b07036dc9fce8c3a706f0fd20191f0826d09f00dd4
franka_panda|box|position|default|1.2|0.3=182a3d8c95357aeb2e5c6b6a5549a21cda31ef9836a395327e0955e80ce1991b
franka_panda|box|position|default|1.2|1.4=87e6e9e5c7ef39138cce4a113f50d3dcdd08ece52a06aeb3ce25261fd9d7d68e
franka_panda|box|position|dim|0.05|0.3=6c5ed3f38f5c275574b7ea1a1ed498ee13e59e1b33548b2a6f83071397b1bd9c
franka_panda|box|position|dim|0.05|1.4=be3218164fc43dd5baba113c29a817707a2ca76b74fcba64c4538f4f68e86409
franka_panda|box|position|dim|1.2|0.3=1f94748a7c1123690d11de18e2f9faacfafd7f786fb84eba3a47a9e1eddc1591
franka_panda|box|position|dim|1.2|1.4=e78f8c20b7963d0213833447788097f94ce4fc7cf7e5cc4a112af48e206d0b6e
franka_panda|box|position|warm|0.05|0.3=f9390aaf21cf5056895a02d3c5f3df863ecf31f26a0f164f1c22b6f44d796300
franka_panda|box|position|warm|0.05|1.4=be8f0b9e6a16fade445f15e708322e5e44088b9731dc0df6aa01f3b16b7654bd
franka_panda|box|position|warm|1.2|0.3=b8f9e3aadf734e0060d5f5b21505d0d3954477729d434c459a8c4444fd11e4e7
franka_panda|box|position|warm|1.2|1.4=497f47a1caa66683347cde52a74dcdb114516d54b6a342afab12e937148c7623
franka_panda|box|torque|bright|0.05|0.3=dcf3166a77fe0d0854e79985a1d9b7b25515ab392713d19125c92ae7d1d0ed59
franka_panda|box|torque|bright|0.05|1.4=2d9817780c656efd1e6b9cfb393af80494b1850d7c3f551685fb633477fb57bf
franka_panda|box|torque|bright|1.2|0.3=e41f43e4f8d2efb226b23f429e943f18a6c9532e98877995eea1378b77cc46be
franka_panda|box|torque|bright|1.2|1.4=354e6f39b732a1c2a7e695a4b626150605aacef5e8075a9bdf187d573a80cdf2
franka_panda|box|torque|cool|0.05|0.3=c07f4c5d3ace5dce7af9c81091205e1fff56932c97cb87cc011873c61aa81f4a
franka_panda|box|torque|cool|0.05|1.4=7564df5528ebabef70ed76e27c8b0090301ca78203e9f2843daca6c5b71fb474
franka_panda|box|torque|cool|1.2|0.3=6f06f419713967d490378f03ea633d03ee75d2ceb7b9b58561aeb8594121917d
franka_panda|box|torque|cool|1.2|1.4=7570109e15e4d267e5c2923b6da7c8b1728a2cf27977a0a78c6cb49cefcec299
franka_panda|box|torque|default|0.05|0.3=3b7f98437177f10990fa71a5e86b1376f9fa9aa9619ef2825c33f4ce07fc25e2
franka_panda|box|torque|default|0.05|1.4=d4e4a2d3f3ec73b1a67e0126cdfd8f50c6ab87fd2babb5879c4171924d4cf308
franka_panda|box|torque|default|1.2|0.3=2d3c41215bc2777e10e1c30ce0c357becc60107fc8e1fba76cc67a3da66ab08b
franka_panda|box|torque|default|1.2|1.4=e5a17be9bc62f1eb93f96cf43015a6280beda2677d0ef917f1af956193131ffd
franka_panda|box|torque|dim|0.05|0.3=ee56a40e8ef9d208bad1f05a68ae33d5c743b3561f1f87b811ef864025babf31
franka_panda|box|torque|dim|0.05|1.4=ff9678eff254b16a6ee09e0302ccc66bc779627e364ab57e2d19b95142ea3971
franka_panda|box|torque|dim|1.2|0.3=6eb18e16ff156693f7d6618825c5c651cb520b28da10b41d2013eb1704d53d1b
franka_panda|box|torque|dim|1.2|1.4=cd88d1271f03d1403c38d5f58e700501cd1c9b52d38fc6f82f735ee548e3ef35
franka_panda|box|torque|warm|0.05|0.3=45ede864d1ae435be8da4fe889ec17a6d81dccc6c03bffb5c655d4e58ec3c387
franka_panda|box|torque|warm|0.05|1.4=19f6d342e13a55ac76a10bc51c85c52036712b665102417c1f3efca5970fd387
franka_panda|box|torque|warm|1.2|0.3=5a11471dad23173a52578b8307f56ec7b9e0b585ffed2fadc302c0b39b20c920
franka_panda|box|torque|warm|1.2|1.4=8e825b05bec93bce2bb15228802c771c1624e0bd16117e59b40d2d311e65d034
franka_panda|box|velocity|bright|0.05|0.3=0aacf44b5c3a231c632e96f023487d929641e331bc30d104e3694fe4412ed573
franka_panda|box|velocity|bright|0.05|1.4=e9134c5ebab69e58e0131120a04cb0d30d8517faabefac9c2b194ef64f600b52
franka_panda|box|velocity|bright|1.2|0.3=05e13a00f6476456dd51b93b606a8c4aeb734ceba3cce96b5dcfe0386976a61e
franka_panda|box|velocity|bright|1.2|1.4=584e0216db18016da2d6f240cb1b49f9a77e658ee6d1ef9949136b9f0bc063fe
franka_panda|box|velocity|cool|0.05|0.3=2073c4eb913d83a26c24d6b374c6a4553063bd873919947aa7a95d9f98981fa6
franka_panda|box|velocity|cool|0.05|1.4=01cd60742e2caa79e8e5dbbbb21ad1fc38719d07aa33f261da051e5a3fe57a35
franka_panda|box|velocity|cool|1.2|0.3=87edc042cfb4d4c36291367b13d60798348a28c8ac04dd6f4b9f5ceaa4655169
franka_panda|box|velocity|cool|1.2|1.4=80cc1f256a285fa89da4b6d47d02dbd4c44d73ac5d76104f1d1592a85e8e2de5
franka_panda|box|velocity|default|0.05|0.3=15f4458dc867476e28e81a6572756f000e59075865d5515d17bf5ccaff8c31d5
franka_panda|box|velocity|default|0.05|1.4=cd33408d0382b330e0a06afe620dd91a3ba3f1d3a37d8580d3c99a9c20fb5fb9
franka_panda|box|velocity|default|1.2|0.3=a232da48be71645dd7b6132e186f059888dcc629bd4de57a795f0daac212c653
franka_panda|box|velocity|default|1.2|1.4=1bcd7ca3fb1bd31b236af73fbdc554cfcf74182202ec1f01e82b363fcb0d5786
franka_panda|box|velocity|dim|0.05|0.3=d98f1e4a0bc2275f14335926048b66ba2febea4bc563efc946cb2ebfd75e2c23
franka_panda|box|velocity|dim|0.05|1.4=39f56ad39b7c6b1c6573a470075693981a3ee5cf835aba400a95f068cc75aeb3
franka_panda|box|velocity|dim|1.2|0.3=de732f3a654f7135ac19eac293ef8ea106a3d4822128fa6d00b4f96b657c82f5
franka_panda|box|velocity|dim|1.2|1.4=ac8ec6ddc05f0faa6d77ac587db7bb6460aa3e8be3be20753001c30ab6db3e89
franka_panda|box|velocity|warm|0.05|0.3=2ef243d2f4869b99bf48e4a168935f560a92c585c39906bf429b605bedd0534f
franka_panda|box|velocity|warm|0.05|1.4=c72ec2c01c6a224fa6afb0559e2d6bba224f8434efa2f471634245bd60889f3c
franka_panda|box|velocity|warm|1.2|0.3=f2b8a2fcba80f4d46093acf865bd34b7482090d7a9d4ff2d1d6d3caeb04f4734
franka_panda|box|velocity|warm|1.2|1.4=750081a660ee2e003a259f1451a721f55fc8549b9721c00ae3de9632bceac2a6
franka_panda|cylinder|impedance|bright|0.05|0.3=a85a5dba98e58d2e43f71d3544d865c8b66d3762fe10a04f6000100f5c085a15
franka_panda|cylinder|impedance|bright|0.05|1.4=2ef6b425bd01f9dd24fc686796244ea08165b8ed716d4c133f8eae9a35978a33
franka_panda|cylinder|impedance|bright|1.2|0.3=ca40a38c7da197b392ce510a2641578d925a6bb01098d5d7ee311e140e1a6839
franka_panda|cylinder|impedance|bright|1.2|1.4=ba2cd1dd4da218ff9c01fc7b6fb2ac625476eaefbd0d5cd5e34546e633c6d3d2
franka_panda|cylinder|impedance|cool|0.05|0.3=db067948df63cf62d0415db4dc57e05b88b1b0f361b1d5a506ddda4793c67426
franka_panda|cylinder|impedance|cool|0.05|1.4=d72a9a007049e65877ab72f65078dd5bd22683c70338d2f5a140f6a6646b414d
franka_panda|cylinder|impedance|cool|1.2|0.3=270e123f3f3ce121c4c2ec8bc605bb97d047d09d11e1d2f90961a0ffbd67b84b
franka_panda|cylinder|impedance|cool|1.2|1.4=992e15b07faf3cc861151b5368a2a1d585f5e1763faa97175a3028b041349927
franka_panda|cylinder|impedance|default|0.05|0.3=35697daddcaba8a1a32a7b25aa2e4fa32e5430be961deb81b2e0c2b286143c6b
franka_panda|cylinder|impedance|default|0.05|1.4=35c167b9cd6c0ce578832b2597a7f2a20d5982d70a2aa9a96b7fc8063f0cc6c1
franka_panda|cylinder|impedance|default|1.2|0.3=6c69b9f60129f6d4d9890deae2b1bae4b6645dbf942a3aeb5f31b3ce60d4cf13
franka_panda|cylinder|impedance|default|1.2|1.4=0f530c01608013539607870a93eaaa59379f3d13fedbaa56d90ad700e0949ce5
franka_panda|cylinder|impedance|dim|0.05|0.3=5309d521f56bd704d212179b12800fef074e94881ccf41e4c6ad9a98ad536d7d
franka_panda|cylinder|impedance|dim|0.05|1.4=c3d0141c2bbd98f1c093df3006d9a2afe13034bf0b6bc4ff9609639369c5d06a
franka_panda|cylinder|impedance|dim|1.2|0.3=77b95d8f7900ffce389605a991e2bbc422222d7f6999430e44d85800cf6a3504
franka_panda|cylinder|impedance|dim|1.2|1.4=33c091b6ced0ab9dd18fdb0ad6e697896e04da7a172b94a3cae762f0370befe6
franka_panda|cylinder|impedance|warm|0.05|0.3=16bbd3d1a966399003970f829a14d905f077948c711fa7a3e6b6259d683e75d9
franka_panda|cylinder|impedance|warm|0.05|1.4=6ec9bf04e4d456256967fb154d8788b7ff5904ac9ace81abdbedeed71d3e6ebf
franka_panda|cylinder|impedance|warm|1.2|0.3=90b32e122acb20bf785b4502eebc88cfb92ed5dfbbccf9d21321073c8eaa705d
franka_panda|cylinder|impedance|warm|1.2|1.4=db7d2756ff924eb03e914b6b97b86cccafc4d12f5f996dbb26ef84be329fa146
franka_panda|cylinder|position|bright|0.05|0.3=9706cc50a4c6cc81bf90f1a0b3cc80f155d236de8b0d0f6c249eecc7c447f81a
franka_panda|cylinder|position|bright|0.05|1.4=763ecfd7fb44fdb334f54e78e2d60afafcf97b7ea0f39ed776e8dc18374cf969
franka_panda|cylinder|position|bright|1.2|0.3=29f54d0b173404d17bd36afcd4fa6bbfcc119278b279e1baf7db6ca9e4b985ec
franka_panda|cylinder|position|bright|1.2|1.4=1301c87aeac0a9ef29610717eeeec16f3f373390a0d4e1cbffb5adeb608653ec
franka_panda|cylinder|position|cool|0.05|0.3=a84b6c03a9943e410d6bb219b5ee99631ece3fe2ce4d7766c911f28c9778c0d6
franka_panda|cylinder|position|cool|0.05|1.4=79e020c16c7a39bd48c9ec5183ea339c0572712e730f742bf234045eaede5dbf
franka_panda|cylinder|position|cool|1.2|0.3=48a6dc781ee288025ea935fe587f1d2056ae30bc1bdeee780686c95d322d2c0f
franka_panda|cylinder|position|cool|1.2|1.4=b68031a78e8de13d5434955d4f857279beee5d6e33846081c63ceec07f563aa2
franka_panda|cylinder|position|default|0.05|0.3=c3877b5ab6413c9bb4826349f2cd8af33aeebc448f16b750e9473c2d6c06b326
franka_panda|cylinder|position|default|0.05|1.4=cf1218453fe08fb26b6285047d0774c1015cf1bb9e3dd68f913f5ee8a84daf2b
franka_panda|cylinder|position|default|1.2|0.3=dbebcbe5dceb730f904eedfa807f2b51a1b74476a58ede298c45e2894fa1b753
franka_panda|cylinder|position|default|1.2|1.4=d404d9ba5ad83b4ea579396c6f45c68378af8a96c3315e21a804f1128f84f038
franka_panda|cylinder|position|dim|0.05|0.3=d30d994f82da6088dd3ecc81056bd37f32cd3c432ba6685b53efee490dcb644b
franka_panda|cylinder|position|dim|0.05|1.4=6b7b80046f63ca355754657d37d120199281e0e00762c0442755bf7d2b493394
franka_panda|cylinder|position|dim|1.2|0.3=dece9f9e8e42f5a768140842d940960a7f6add3ef7ec5db78a92c4a8504c3f22
franka_panda|cylinder|position|dim|1.2|1.4=508c0c6ec448bf635cd2ab616b3e8996fedb51ecd6e44fea363a169bf23e79fd
franka_panda|cylinder|position|warm|0.05|0.3=120a8a8ac324c0dbd442dcc6477aa85396369d85f1a47cb1d0c0b49b611990de
franka_panda|cylinder|position|warm|0.05|1.4=20a297e272658df108b15e964030bbbb3afafdb0cb3ab6a77edf9c5eda0f1db1
franka_panda|cylinder|position|warm|1.2|0.3=94a218a31270203f1702d91b0547f3046c2f9f5bf435f724ff8b97b730081352
franka_panda|cylinder|position|warm|1.2|1.4=12236a5366e4ab1e865bb7fa6853adeacf6ec25a57916e13debb9bb986429751
franka_panda|cylinder|torque|bright|0.05|0.3=27f02dbfc21759b3b2b84e5821e9cdae8761abc938d636c43f3879237a809fba
franka_panda|cylinder|torque|bright|0.05|1.4=311ff59ddae97ce927018d7d484e71ed7646a68481a558e060ef2b517a114a3b
franka_panda|cylinder|torque|bright|1.2|0.3=477313d1d3195b0ec81e8977a6141f734490cc8266b7b90f0878858e5c8726b8
franka_panda|cylinder|torque|bright|1.2|1.4=8dac3b6891d843435f75810e03d935d85af83c637f6556732f125b42940a7d13
franka_panda|cylinder|torque|cool|0.05|0.3=a830ae7386fdb30ebe806ea77c4c9dfa7785f12bf85412c66e0ddf902340e529
franka_panda|cylinder|torque|cool|0.05|1.4=ea6b37317eabaf03cc234b14e873ff13bd3fc8b690c832a1432a89b13fd09abf
franka_panda|cylinder|torque|cool|1.2|0.3=401e26ed8878804c6952e47c3b535f1831d353e4ea7d1b5ee54cfca881b0114b
franka_panda|cylinder|torque|cool|1.2|1.4=9d4ca4e6ce44055ac05ba6a38d0fa8b97b7149cb8e58bc9714cb356f6b408b0f
franka_panda|cylinder|torque|default|0.05|0.3=47277722987af6010a2e9db6602aa954e6ebfd232938e667db2f1c807e21f1b0
franka_panda|cylinder|torque|default|0.05|1.4=186b6718ca856903c6712dbf2bf779611a72122736303328002acdeb184fac53
franka_panda|cylinder|torque|default|1.2|0.3=e8770eb31a575f37e7d23a8f08a49e62f7f6a4b804588e24cee615590a3a163e
franka_panda|cylinder|torque|default|1.2|1.4=dad10cd125397b8a980e27f9ac795697276ce44360108f2bd0825999b971a3f7
franka_panda|cylinder|torque|dim|0.05|0.3=215375f37dda4eb9b5fbfeb16c53c10631800838c1e66895a3407ddd113a1058
franka_panda|cylinder|torque|dim|0.05|1.4=721fada78ce74be4ac707f52b2514e2c061877d7144ecde318b347875d402296
franka_panda|cylinder|torque|dim|1.2|0.3=dcf423ae75bbf950d0a0e20475c689fb3e36206bb3a59b515686f0213dc2f11b
franka_panda|cylinder|torque|dim|1.2|1.4=90757c648558839fe549b91e4f855f8f223ba18ca64740c9bc68130de644c17e
franka_panda|cylinder|torque|warm|0.05|0.3=091f33cec7845b32b99aa32aa4f948f433bad59de848abcb740066d6e6170c67
franka_panda|cylinder|torque|warm|0.05|1.4=29c9a9c1c35a4f2db7e17afd680229e86edce15949eca3f42b3a6fb1d68582fd
franka_panda|cylinder|torque|warm|1.2|0.3=2afde4a3db234f24b7af248bde8a79a84ee14a7890ec4867834cbf25b8d568d6
franka_panda|cylinder|torque|warm|1.2|1.4=2e355cb583dc8bcb7f62e4dfdb62b781f9f4f22ec7527b71eb4894fb23aadc50
franka_panda|cylinder|velocity|bright|0.05|0.3=daca243a82d423005e1ed5265338ec562e1bc49330fe0d0842a83e77383f4d1a
franka_panda|cylinder|velocity|bright|0.05|1.4=13480908427d3875f5adaa2a4b11c3eaa45428f4badd4816a6a5948f7263679c
franka_panda|cylinder|velocity|bright|1.2|0.3=88353bffa79cf6d03352d3a6b1883494bcdafe1edc30d96ee3d4a3971abd96d5
franka_panda|cylinder|velocity|bright|1.2|1.4=d41dda8d63dcfe8cec9ffc6c1503df1b28f1623aedff0388c9b77e22c1621e2c
franka_panda|cylinder|velocity|cool|0.05|0.3=aaf0af7781563279c7ec66051bebdbf20eeb4d7c658610347355e7261d970f7d
franka_panda|cylinder|velocity|cool|0.05|1.4=a8e8b1331d58a69b454660d18359a1c0f36c1f48920d0c5bfd4241e7f8b24fdb
franka_panda|cylinder|velocity|cool|1.2|0.3=edd7e36a66a549ec7b291adf464fefa38b3d500103dd141cc3f1b5a5e9c7cbf6
franka_panda|cylinder|velocity|cool|1.2|1.4=73f602501115458748d9dd70bd20fde4a6515a10e4c5e4674fe9f8ca86f04da1
franka_panda|cylinder|velocity|default|0.05|0.3=d1e7df549ed2054cf73aab60d86d5b4f5c10ee69a8b0d7fcc17fa469a9cf111a
franka_panda|cylinder|velocity|default|0.05|1.4=ba22774cf81dc2079c003f59cf956a5ec835a9e765b63a2223b0982b22132be1
franka_panda|cylinder|velocity|default|1.2|0.3=9540f65ad0e575fb06d5308af4397b8394be6964eaf140264a255332dae5c07f
franka_panda|cylinder|velocity|default|1.2|1.4=e14c97794fd56faa3d4d60f5555c828c6ddefd5194b9e9d6cc711f2b54c2fa62
franka_panda|cylinder|velocity|dim|0.05|0.3=9f18a7e4458af59b2cc4070324c209016100c70db9283eb808a5f45d5097f582
franka_panda|cylinder|velocity|dim|0.05|1.4=f1c53f0c36de6efe2b62d88ca965afcf5d7cca1c6a8bc26695f05726d680aa37
franka_panda|cylinder|velocity|dim|1.2|0.3=a65cdea25c6764be4d7954f8cd47e6f7c58259ed68bc8b686f65b8af66f837ff
franka_panda|cylinder|velocity|dim|1.2|1.4=dbc8799c852bd19897cf3e41f78f832a2d7583e5e2525de26a5d7176117b6ad7
franka_panda|cylinder|velocity|warm|0.05|0.3=7d51eb98e6b6ca15f37ffdf185ee7f5acf9456bfd04954c520319b5de75f4d07
franka_panda|cylinder|velocity|warm|0.05|1.4=d2c4226cc853f243166d7089d80219dd114ed3ee0d4e5184e2b671a90cf23a0a
franka_panda|cylinder|velocity|warm|1.2|0.3=16da203c547cd4cea3b8e479c754b45fae123003ddb280ae4369e761c971e2e0
franka_panda|cylinder|velocity|warm|1.2|1.4=3431985eac72700b60fdc35848d256acf919eeabfcfac626fdade5c9b7d2d0ba
ur5e_2f85|box|impedance|bright|0.05|0.3=04104fbe71dc35c99988f830805f9e1a901bee09cd7ad58155002c5213e5e7d3
ur5e_2f85|box|impedance|bright|0.05|1.4=108aed51573e756c3c549fa1604af573014609aa19afcbc3dea329e78f041771
ur5e_2f85|box|impedance|bright|1.2|0.3=0c4caabeedfc0d324cf2bde311638f69350aa3b1c8fc69d52cc2f6b0578365a3
ur5e_2f85|box|impedance|bright|1.2|1.4=80fef14909f79566a13ee70d72cc77fc20a466b348a1144a8624393e21375708
ur5e_2f85|box|impedance|cool|0.05|0.3=cc6ce657e3c1aa904cfae3fa76846374564a1264222b25634d099c2bac39de99
ur5e_2f85|box|impedance|cool|0.05|1.4=9654b6023c7246347a2c6e739591ac51292152348fe514f1496d9a9b4840edf0
ur5e_2f85|box|impedance|cool|1.2|0.3=d93e70132f7a739fbd20fc5129549e0eb489c219e935b76368bec5104a02b31d
ur5e_2f85|box|impedance|cool|1.2|1.4=e89d5a302e1d967180541b47008a87a86c8a9e69e0858d71106e2394dad538d8
ur5e_2f85|box|impedance|default|0.05|0.3=1af5ad2ff0eb5ac8be16563ad90052b0af197435f3501dbf97612369cd8cb298
ur5e_2f85|box|impedance|default|0.05|1.4=3311fa75c53e1e5d9b0348611327094ef08f34eedce6a264fa5a22c5207d5f0e
ur5e_2f85|box|impedance|default|1.2|0.3=3bc975dc47ddcec1012df85e6147c147f01829eb4ee67c9508f60f1c88406a9f
ur5e_2f85|box|impedance|default|1.2|1.4=755260a937004cfc7c0f6d912f87869740da9b70924e84e146a650f961e6c6e7
ur5e_2f85|box|impedance|dim|0.05|0.3=3549f16cdabae02192e643c0c575d296d99c8f2904ef7e9b878d2dba64619ddb
ur5e_2f85|box|impedance|dim|0.05|1.4=24443a2da6de076618c3cc05454f39aa605b26004819b73a2f5af713aa4d9074
ur5e_2f85|box|impedance|dim|1.2|0.3=e38de6b58d68716c79a4a721e9d35d61e70a54b175e098f3043d69cc17361a46
ur5e_2f85|box|impedance|dim|1.2|1.4=d0a3047dc67ca95dfc4e741ebab65edc82142a6edb173eedcfd63706924b3847
ur5e_2f85|box|impedance|warm|0.05|0.3=264a0c9c2d0520472d6225ba0157211ace9da2aa6f0f5b279b93daa24032f19f
ur5e_2f85|box|impedance|warm|0.05|1.4=4d5e4e1ae797089dd588e8068401798d173c991e6d71566c5e6839ea794ae683
ur5e_2f85|box|impedance|warm|1.2|0.3=a1eac372a2bbb55da6cac924e3f0804a71e6b333975ae494cf736f847f8d6ab6
ur5e_2f85|box|impedance|warm|1.2|1.4=1e09d2738887c1659dfeb802bd0f946f3bd8a4678b76ceeeae40968d2a4392b7
ur5e_2f85|box|position|bright|0.05|0.3=f9b8a102e1f162e83541bfed6785b5168b8ca46f0955314cc6a3ac1dd926da35
ur5e_2f85|box|position|bright|0.05|1.4=c8540cec574543adad6cf55a7e450c4502ba34a6ccae08c36b9d46c3f4fd262d
ur5e_2f85|box|position|bright|1.2|0.3=4087e0daffc167d7ecee4b469cbdd692152500a74255eec18b6e13a5b39e72d6
ur5e_2f85|box|position|bright|1.2|1.4=5dcfeb0123022213e52cc6012fee34e917463cd0f6af029eba6124271e4f1786
ur5e_2f85|box|position|cool|0.05|0.3=1c1be9b46e8249efa6a19bfcb4243b40f56a859f876434900b4efbdde32de20a
ur5e_2f85|box|position|cool|0.05|1.4=885e26e54053f38154da4190a57076fea5bb83e833c46141aed2d3b8dcce79c4
ur5e_2f85|box|position|cool|1.2|0.3=c0c2d20a099be963e81fa2813a514fa39a19d4eee9b05ee599ba5288aecccc1c
ur5e_2f85|box|position|cool|1.2|1.4=60fd76f32c74723ff8a3d34f43faf92099af6e37a80930890a8083dfa23b75b9
ur5e_2f85|box|position|default|0.05|0.3=fdcf7bd1612b5aab5bbfc2109a5e16e3ef898182758d4deebe1660eb6daceea3
ur5e_2f85|box|position|default|0.05|1.4=cbce10a3d24dfa45cb3fad168c8ac5ddcf2a4351d81b5b5972a2155da7d6b53c
ur5e_2f85|box|position|default|1.2|0.3=a9251567a2792f4a3360181e22932733ac399aaddd8e51c47945339bb9a87029
ur5e_2f85|box|position|default|1.2|1.4=900e51ad86ee3cdcb825fcf89cf07176f49c7e950e7158fd874b4550931ff764
ur5e_2f85|box|position|dim|0.05|0.3=ed3b514e03ef5d773f14d5c908062bf3f988b473212303a60a1d247c1ee80000
ur5e_2f85|box|position|dim|0.05|1.4=f4af976189395fcf9fe7c852a7caae4936be1f70a4162f195b6bc1288c374eaf
ur5e_2f85|box|position|dim|1.2|0.3=9f2075f34104268e82ae5ff39eb70f0590fb0b6f0d7f6d8bd0b6fd4f1f40966c
ur5e_2f85|box|position|dim|1.2|1.4=42df380eccdf91c71b436251f541f29ab11fe9dc29ce5e333a52276f96c09d32
ur5e_2f85|box|position|warm|0.05|0.3=3f2b82c768754b228065aca741e92ef09473534d3920c6e25952a7a67a2599c8
ur5e_2f85|box|position|warm|0.05|1.4=2c67d9e201abbeefaacc7cec49f96648321a6c7ea7f028d8ce65b7f97cb66b7a
ur5e_2f85|box|position|warm|1.2|0.3=3c41396ac7bf94280f7818fdcd91e7d1ea7040996eefeb1a81cf1e01af447bc5
ur5e_2f85|box|position|warm|1.2|1.4=a6a4c41a7bdb08f0809d829de18c3206d4ff133ce1bd9fb8ccf9d045c80f943f
ur5e_2f85|box|torque|bright|0.05|0.3=8b310155c194eb8421a9a43c9bf99726a30cb2799144a819ac787914df0d11a1
ur5e_2f85|box|torque|bright|0.05|1.4=fa987c032650f8de50d9ed0cffa2ac9377aaf9799ef9780023a8a7352a130a54
ur5e_2f85|box|torque|bright|1.2|0.3=53dc3d7e246bc8a4b8c0a447fd1737047f33364c2b36ac57c41fb670b8a378eb
ur5e_2f85|box|torque|bright|1.2|1.4=3e0f02841276922736cab907ac967cebc7f4d944624f70f539f9d8f776ce7b5c
ur5e_2f85|box|torque|cool|0.05|0.3=6cfbfd01505418fb4cd8336364b9c7319064bedac7c58295d35bde59939e1d94
ur5e_2f85|box|torque|cool|0.05|1.4=9cd8980aba3ec70980cc2d53ad906748b17316415bf55f466377ba180d67b133
ur5e_2f85|box|torque|cool|1.2|0.3=63c33a08c1ccc683aa4f470960231f90750d45d8e5eb31e75c4653e6a2bdf2bf
ur5e_2f85|box|torque|cool|1.2|1.4=ea242ab8c0571a72fc645abd1910a33f8569e0f50b9caf2a31983ef7b7b526e6
ur5e_2f85|box|torque|default|0.05|0.3=83cb07ef326745469478a84a089c6958a9590613105fbf14a1c4a81e2992764f
ur5e_2f85|box|torque|default|0.05|1.4=553babedb633aef64175aada6b14db06b89847664c8444dcc59b55065b5c94ee
ur5e_2f85|box|torque|default|1.2|0.3=133459973e3cdc23f84cd364c074c0892db273445432a9357790cecc50d109c3
ur5e_2f85|box|torque|default|1.2|1.4=e948ccc8be6ea6ad09aa56872d7e1d761aa88c0129e4e038da8d6da680c0aa43
ur5e_2f85|box|torque|dim|0.05|0.3=2fbe4fd64dd1b8470ca606f3f9d53848086a1bfc2a62606a8b1d116d9973e351
ur5e_2f85|box|torque|dim|0.05|1.4=7f8378151369d643c7c07820001ddfd23980832142a07f7bbaeaed9b6f7eac5e
ur5e_2f85|box|torque|dim|1.2|0.3=347e5fd65f3e5321f1bcc9afdef0117ee1773ded682c6e062be36aa92ec42a69
ur5e_2f85|box|torque|dim|1.2|1.4=0cc3c844b25e7c3421c2be7518c0f4ce7fdfcdb7106e8dd67647f9fc52631b80
ur5e_2f85|box|torque|warm|0.05|0.3=3d766497d40bab5547d3b9c545cf8a46c58b0c1617e79430127c2ccbe83df8fa
ur5e_2f85|box|torque|warm|0.05|1.4=6460acec7868d480627ccb0027fab3dc31230c4aa2ffeb794f181e7681bca44a
ur5e_2f85|box|torque|warm|1.2|0.3=0a892c337aaa671dd7510aac77d5d21e15094aae83a18b26a634d8fceaa9bfcb
ur5e_2f85|box|torque|warm|1.2|1.4=23d67583f73107c45ee66adc24a770c7eb5c7dbcf23857f1709b85db9559a9e8
ur5e_2f85|box|velocity|bright|0.05|0.3=498dd6bd2eae2572df6f77b618c3e3f0f052bda4a650083023b95d5a22a8bcba
ur5e_2f85|box|velocity|bright|0.05|1.4=4d8a17a4769feab94003cc39773887c6c0cd28b9e7e394882937a6c86d69b8b2
ur5e_2f85|box|velocity|bright|1.2|0.3=a729c196d811814bf8d1491a07d291018472b5cb3544f1debf5f7acc1bf4c743
ur5e_2f85|box|velocity|bright|1.2|1.4=e0f8a8e5b835811edfb314fe2aa89ee48d994083b82499f05edf003604fbf7f3
ur5e_2f85|box|velocity|cool|0.05|0.3=24ffc708aa9c86e4cdf0093e96dd623f24fdea19943d54978eddf08dadcac262
ur5e_2f85|box|velocity|cool|0.05|1.4=d3fb375e61620a720713b3efb546b2a6691c9e5cb9b8edcfd1e12e2a5fcff2f1
ur5e_2f85|box|velocity|cool|1.2|0.3=c3ece51c26b9aa38e3835b8a69ed3f9751db344365f18fcaa06bf3968b99eab7
ur5e_2f85|box|velocity|cool|1.2|1.4=32c2c1eb031dba3347909243a9f9de2f3862ddd59e703dc32d25905bb74429ca
ur5e_2f85|box|velocity|default|0.05|0.3=4030e34d08dded2c60e6f2272377de24d806d8acc10dcb484358ca319c5a3ed3
ur5e_2f85|box|velocity|default|0.05|1.4=cc64e1859a7dac6e878fa9e3df313286fe30fd4ef053b6f1918fb48a71059aa0
ur5e_2f85|box|velocity|default|1.2|0.3=85c4047031481ea8a5e69a0d8aba7a70b24b39dd35175de890cb4a285fd5aead
ur5e_2f85|box|velocity|default|1.2|1.4=8ce8daf0b176c2eaf71ccf2252b1d28850e6ed9be4104b1bf05651b100c6e123
ur5e_2f85|box|velocity|dim|0.05|0.3=78e95ddf485d727d04433e32d6d60c68bd1b0344999dc83ed507ea622ff26a4d
ur5e_2f85|box|velocity|dim|0.05|1.4=7a133d4519f6fc52e250a6a05bd3aca99f2319ab80c5270c6e845a96222f582c
ur5e_2f85|box|velocity|dim|1.2|0.3=a30e648efc2827ce6489757f70543407eb8e3dc7a7e5fcf4f642536f7d57215b
ur5e_2f85|box|velocity|dim|1.2|1.4=008a5c7853b4ecfb42ab3b0b8ce02ae1b850e2a6cef1b2dce990aa1bd570ec77
ur5e_2f85|box|velocity|warm|0.05|0.3=62b8f7be92a032f41ae83564bc39101a853ea071e7bfb30b5e59d7cd8e48e1ae
ur5e_2f85|box|velocity|warm|0.05|1.4=b0ffc75bc37d2b85b201a982321e6147064020c18af5cd595bca334fd38907f1
ur5e_2f85|box|velocity|warm|1.2|0.3=0d28274e335ddc7f0823436d8bac2a51e4da20b10f481c845e82a2e94dcc538a
ur5e_2f85|box|velocity|warm|1.2|1.4=62cd12ed9e57033ac3bb05e5eeab280f10402aa66e7f2bf6b9dc42d649ae8ba3
ur5e_2f85|cylinder|impedance|bright|0.05|0.3=228b5e98b3a87b44526b0aedcd9f872d6f352db3d5868a63487712fe77a0611a
ur5e_2f85|cylinder|impedance|bright|0.05|1.4=41ff460260b2f6982e8b3c53211cfa18166d6215cdcbb847b04b1cea2d9678e5
ur5e_2f85|cylinder|impedance|bright|1.2|0.3=ca2ad4a00b4473f1c35e945ba5a659d0a232a6d7a743f64a2d8d556a312ce8f5
ur5e_2f85|cylinder|impedance|bright|1.2|1.4=38d1b9ab30622cdcb8cc25c3767e98d0489fa6a5c0a4b1a67200b71d71489527
ur5e_2f85|cylinder|impedance|cool|0.05|0.3=3cdacf2dc09e84d071392377c5b0b3dede2df528e1142a21a0e917f6637565b5
ur5e_2f85|cylinder|impedance|cool|0.05|1.4=977ddf2167d7d169ddff10ebd01aaaf228b4f190148d4287b685edffc8b0455b
ur5e_2f85|cylinder|impedance|cool|1.2|0.3=d6c7a9e80b34d059358b09704c48964dbe30b957335ee1421ad3c56c011fb50a
ur5e_2f85|cylinder|impedance|cool|1.2|1.4=d438c569be18c5013609e043346cb56d961685bc3319e55caa6d116df095254f
ur5e_2f85|cylinder|impedance|default|0.05|0.3=d73b2fca87f8d732c7a7ee1a2f309f0e84135146700f88732410f69b1f1c9fe9
ur5e_2f85|cylinder|impedance|default|0.05|1.4=a53f41b3cdfe35599d9b5c493240898655228aacb0bea2129e795fd7654ef2e6
ur5e_2f85|cylinder|impedance|default|1.2|0.3=72c0a8e2ad01a2c3f253717805441e18a672f72c1f566fc1abaf6fa400619286
ur5e_2f85|cylinder|impedance|default|1.2|1.4=481fb43b1aea5b97338ed4062a3b8437dfb2cf999436fae5e487928c92731c79
ur5e_2f85|cylinder|impedance|dim|0.05|0.3=972ba59f8b614c0d41b33a6c34a0a27d906d47f028c3cf560d3db5f50d8d2635
ur5e_2f85|cylinder|impedance|dim|0.05|1.4=13229156dc312b7473a5b7f5531253e972926e837e5d150d033aa0a729e34198
ur5e_2f85|cylinder|impedance|dim|1.2|0.3=081aed148446265bc3bbe7258be33519cb551687c7e049b6459e9c1d06c945fc
ur5e_2f85|cylinder|impedance|dim|1.2|1.4=e86b8a52925472581f4c77fecae8f8c859f4e647667047176463c517f570fa9e
ur5e_2f85|cylinder|impedance|warm|0.05|0.3=0634efb0813ea56f8ccda2094ccb86031af23aca00605e3c5ac2fb0f7428b862
ur5e_2f85|cylinder|impedance|warm|0.05|1.4=91d84938a3f2f43bc927c7a816ccece4a1597593ac2e0101462571e4c42ce6c1
ur5e_2f85|cylinder|impedance|warm|1.2|0.3=3e341b161d378f7e45e90f883cd634bd5983ccd9c44d869fd0fe4844a96b91ba
ur5e_2f85|cylinder|impedance|warm|1.2|1.4=897ea1cda9b2c2b456f7f2db117998e3392bcef13c73b665fb48d579428f897d
ur5e_2f85|cylinder|position|bright|0.05|0.3=f9fb03f14ff97f4a0a16601a857a6d3e78e88948c02d8df342125235d5b7be5c
ur5e_2f85|cylinder|position|bright|0.05|1.4=58c59427e4cf9d446611ad3eac80872c3843b69dac955953b981561f00549750
ur5e_2f85|cylinder|position|bright|1.2|0.3=9497e515289725de15beb20fa1593a91cd81751e203ef9b0efd9cf7c829dadf3
ur5e_2f85|cylinder|position|bright|1.2|1.4=298b73ac29d3c5bcf41f21c969e9de7339a6705fab041b2fefabb8d39db3161a
ur5e_2f85|cylinder|position|cool|0.05|0.3=9bd87f70154a39dfc534be5946c247bf2236f2892f9e638b54d28887eaf5b55b
ur5e_2f85|cylinder|position|cool|0.05|1.4=268dc42656d849674387db9309c3ab027e2896a3f2a14d5e6710d1405ccf0d92
ur5e_2f85|cylinder|position|cool|1.2|0.3=d5fa00980ced2ea41fcb620fc00c3a166f9b735f04919f80434410ab97b38d92
ur5e_2f85|cylinder|position|cool|1.2|1.4=be5f4f040e74957c2c639c6e3f67033a10b19731e23e4748dc5cc209e4abf3e0
ur5e_2f85|cylinder|position|default|0.05|0.3=2e81c65d058d74b1ad2622a3912e75c086e42352ce741bc418defeeb088065cd
ur5e_2f85|cylinder|position|default|0.05|1.4=6f4ea3e4035a806904efd88f14b3f0849c86d05433d31b27bda77b378ec5fd9d
ur5e_2f85|cylinder|position|default|1.2|0.3=6fa04cc5439a06d1687d9f80de6340ce718f4ed6adf8434a79eff3ed03352dff
ur5e_2f85|cylinder|position|default|1.2|1.4=4a8d238e91e8968311bab124139ecf62b86dfc6de0534c8bfea8c807495f74db
ur5e_2f85|cylinder|position|dim|0.05|0.3=1a0e025853571e6d5e0e974b23d3b3aebc7eee3f8734ae03b728140703803fce
ur5e_2f85|cylinder|position|dim|0.05|1.4=0478525e72593fff9d988da83548f4d0484704db51ede585c0f197eaf9142b10
ur5e_2f85|cylinder|position|dim|1.2|0.3=c83a6ab8adbc62c671d8198c26fb5e313da96edf50a578796004470bdc662368
ur5e_2f85|cylinder|position|dim|1.2|1.4=9582dd308fe5b90057ca7f499923f29e0096ef4421261ecef95c0b26cb8989fc
ur5e_2f85|cylinder|position|warm|0.05|0.3=ca754acca4ced0bca7eed9678b4cd13e95f136583fc64e7b540588f15e8258da
ur5e_2f85|cylinder|position|warm|0.05|1.4=63fac83f64149dd299fab321f9702b966d20de53b723769259e02fe77929678d
ur5e_2f85|cylinder|position|warm|1.2|0.3=65ece6571ffd2d98ade134279e50e78304dfe8b9fbecec52dc5627f971ccbb2d
ur5e_2f85|cylinder|position|warm|1.2|1.4=54585bb4e8d1acd8fcab5b5a88aca0ab0dd7db5bf8a6159a761aaed300a60f5c
ur5e_2f85|cylinder|torque|bright|0.05|0.3=1decb82dd8196bb36bf701f916a256645226c9bc02162c1f6a607051f6262dea
ur5e_2f85|cylinder|torque|bright|0.05|1.4=e7c800db2ad2aa940555a05f6a12bb894087b0081457683cf0163e4f55a4a9e7
ur5e_2f85|cylinder|torque|bright|1.2|0.3=cab971d3cc959845bd3351d788cbb2ca9a0ff5ee027f265b112c208c160268f4
ur5e_2f85|cylinder|torque|bright|1.2|1.4=3a77b1ad257af2713ab8bffc1ac39e034420282c5f00a41b0ef8ba4129b03f36
ur5e_2f85|cylinder|torque|cool|0.05|0.3=5ab8734ada44687dfcc9b23a2c2c7ff79cf3930c75740c1e80dadf7f789c6686
ur5e_2f85|cylinder|torque|cool|0.05|1.4=2b66c8958215583915e1d376fea1ce5df8f661e27acc1d249e593ab92568fdbf
ur5e_2f85|cylinder|torque|cool|1.2|0.3=ff0c36f7dd245783281d592675738edda3d2e628618c40c0379b2d4d99945b70
ur5e_2f85|cylinder|torque|cool|1.2|1.4=280f075eef81519e6fafdf1e2bca527614fe4c26f5f262595d8c085ef380a576
ur5e_2f85|cylinder|torque|default|0.05|0.3=f3e7f1d6cf3b638bd49773fb57523d87da6fb9a1ecdea1ad6d357f58ed03857b
ur5e_2f85|cylinder|torque|default|0.05|1.4=f3b61dfb0ce7c58066edc69e7f2748816730009c9aa6f04d627fe787501ac088
ur5e_2f85|cylinder|torque|default|1.2|0.3=b4a5e5068c4b08938abcca0d8b5216fc132bca648540ccf81933cd8362283bfb
ur5e_2f85|cylinder|torque|default|1.2|1.4=6f6bde702eedf23830466d41c9fb3982cfb9b31f535eb7316a027cc8d892a71f
ur5e_2f85|cylinder|torque|dim|0.05|0.3=855791721d31945026f06f7101af088bce5064987a11a97aa640c9841872f476
ur5e_2f85|cylinder|torque|dim|0.05|1.4=335e6384e71054538ed61628c2ffccfdb991a4592a52c7a6ad20a8a5ed5b1366
ur5e_2f85|cylinder|torque|dim|1.2|0.3=f5318b74b3a7ee62ded7377eb48fa026b9a6b3e5d9346e03a59d6b0928ca94c2
ur5e_2f85|cylinder|torque|dim|1.2|1.4=eaf5b8fdaf70b74716830cc9225420743464eee32247045dd65b07e1e4d67524
ur5e_2f85|cylinder|torque|warm|0.05|0.3=e2661cb34cf1a6e2550fb375cb0d9e5ea5e6d4e7e5d377b9b4452e12d7d259bb
ur5e_2f85|cylinder|torque|warm|0.05|1.4=a79f49fcec7007eaecff02cd9074a61b7d7b880fd350b74825faf283461723a4
ur5e_2f85|cylinder|torque|warm|1.2|0.3=1fc4becec9e93520f0de58d397f365cfcd981143cfef86a390f87ba6b0f291c7
ur5e_2f85|cylinder|torque|warm|1.2|1.4=e9b6c65e5621e19e8897e607532c70591599295b9069c67853e583723bc72aaf
ur5e_2f85|cylinder|velocity|bright|0.05|0.3=1365efd20a9e2f01a8c4124ce138109262736d99ef19e3f1fe5bdbfa9a04d84e
ur5e_2f85|cylinder|velocity|bright|0.05|1.4=55514bf36929f3fa5c7454ceba0adc7a2c232dfa1121f82ff4e26d1b92b1b291
ur5e_2f85|cylinder|velocity|bright|1.2|0.3=1965344b000c4f4dda2c575f44e219d8e14a0d756a6094b7497fa04495a9f721
ur5e_2f85|cylinder|velocity|bright|1.2|1.4=03fdd19a0965be3aa78c1ccd9cd31f4b4b34b0300bedb38e2f28742f0288ccf4
ur5e_2f85|cylinder|velocity|cool|0.05|0.3=414ab007a3be8f3f2fb9bce630daa6cb101681098dcb9c6177c7255536868d39
ur5e_2f85|cylinder|velocity|cool|0.05|1.4=b6a11ad0c8ec5d1ba0187a18c2e74633285dce79fff9ce4123a4529d54134d27
ur5e_2f85|cylinder|velocity|cool|1.2|0.3=84dc37c050929872ed013bebb58d5fe4f0e3028359c11b6574cbda5a6d2e0a93
ur5e_2f85|cylinder|velocity|cool|1.2|1.4=3f38ad8ca9598a67948d17a53fa100b881e0450d08cca2d6545d86d3c489ad37
ur5e_2f85|cylinder|velocity|default|0.05|0.3=c097454f3a0391cb698f2d0497ad3c7da7091cdd2ee9a4dd88af991817d6c1bb
ur5e_2f85|cylinder|velocity|default|0.05|1.4=9cbf348b874f783d8a04e73e3b59e4420dac4146ff23281ed0e35a4835c200d8
ur5e_2f85|cylinder|velocity|default|1.2|0.3=7d58cfd235d5c4f0dcc56774c8f86b4de782d7f19e363ff4b150157c333da72c
ur5e_2f85|cylinder|velocity|default|1.2|1.4=ceef0c09a78f7c877d599871fd948f57ae4005deb3c3c6e3da7613b7fbedf3d3
ur5e_2f85|cylinder|velocity|dim|0.05|0.3=778598d253f8cd435a63b4399c371990a03195e808ec1f45020af7acfc90e27d
ur5e_2f85|cylinder|velocity|dim|0.05|1.4=4ce646136d1bbcf32b71d4fe79ffdf60735bfc3005ea4a327b1a00655895f243
ur5e_2f85|cylinder|velocity|dim|1.2|0.3=ceb96650439e76759b4a1d87a8b141fe56559a55e625ee168299a9ed46fca71d
ur5e_2f85|cylinder|velocity|dim|1.2|1.4=437ced740a66678c98f2d005697834a80bec70018e8763b1c0ac1adc75e50be7
ur5e_2f85|cylinder|velocity|warm|0.05|0.3=7155802606ab3ef7a60abd960304c13099a780c9d63aafa6a5ad002d19ed2517
ur5e_2f85|cylinder|velocity|warm|0.05|1.4=8125b985c510bba865603bb153b4a7e6e3ed092c01ebf4fd58fba947d34cb04a
ur5e_2f85|cylinder|velocity|warm|1.2|0.3=fa82754d58aa32b2b9828d5e28103ffe3e7868bd3ee1e35185db1542187f14b7
ur5e_2f85|cylinder|velocity|warm|1.2|1.4=d33b9c75d4ed963f61c5e022cd702aa16c9fc4605e5f24cf564d337f8f4d6942
"""
MJCF_SHA256: Final[dict[str, str]] = {
    key: digest for key, digest in (line.split("=") for line in _PINS_TEXT.split())
}


def _grid() -> list[tuple[str, str, str, str, float, float]]:
    return list(itertools.product(ROBOTS, SHAPES, MODES, LIGHTS, MASSES_KG, FRICTIONS))


def _key(point: tuple[str, str, str, str, float, float]) -> str:
    return "|".join(str(v) for v in point)


def test_grid_matches_the_vocabularies_it_pins() -> None:
    assert set(MODES) == {m.value for m in CtrlMode}
    assert set(LIGHTS) == set(LIGHTING_PRESETS)
    assert sorted(_key(p) for p in _grid()) == sorted(MJCF_SHA256)
    assert len(MJCF_SHA256) == 320
    assert all(len(v) == 64 for v in MJCF_SHA256.values())


def test_builder_without_layout_reproduces_every_pinned_scene() -> None:
    mismatches: list[str] = []
    aggregate = hashlib.sha256()
    for point in _grid():
        robot, shape, mode, light, mass, friction = point
        params = SceneParams(
            object_mass_kg=mass,
            surface_friction=friction,
            lighting_preset=light,  # type: ignore[arg-type]
            ctrl_mode=CtrlMode(mode),
            object_shape=shape,  # type: ignore[arg-type]
        )
        built = build_scene(robot, params)
        key = _key(point)
        if built.mjcf_sha256 != MJCF_SHA256[key]:
            mismatches.append(key)
        aggregate.update(key.encode())
        aggregate.update(b"\0")
        aggregate.update(built.model_dump_json().encode())
        aggregate.update(b"\n")
    assert mismatches == [], f"legacy builder output changed for {len(mismatches)} grid points"
    assert aggregate.hexdigest() == AGGREGATE_SHA256, (
        "a BuiltScene field other than the XML changed"
    )


@pytest.mark.parametrize("robot", ROBOTS)
def test_default_scene_and_custom_cameras_are_pinned(robot: str) -> None:
    default = build_scene(robot)
    assert default.mjcf_sha256 == DEFAULT_SCENE_SHA256[robot]
    assert default.asset_manifest_sha256 == ASSET_MANIFEST_SHA256[robot]
    cams = {
        "wrist_cam": CameraConfig(width_px=640, height_px=480, fovy_deg=58.0),
        "third_person_cam": CameraConfig(width_px=1280, height_px=720),
    }
    assert build_scene(robot, None, cameras=cams).mjcf_sha256 == CUSTOM_CAMERA_SHA256[robot]


@pytest.mark.parametrize("robot", ROBOTS)
def test_explicit_layout_none_is_the_legacy_path(robot: str) -> None:
    assert build_scene(robot, layout=None).xml_text == build_scene(robot).xml_text
