#pragma once
// Freestanding single-header MNIST classifier: #3 SanderGi 126B (97.21% on 10k test).
// Zero heap, zero OS/POSIX, zero libm, zero libc++.
// Usage:
//   #include "sandergi126.hpp"
//   int digit = mnist::s126::predict(img_28x28_u8); // returns 0..9
//
// Automatically uses ARM64 NEON when available; falls back to portable scalar C++
// for microcontrollers (Cortex-M, ESP32, RISC-V) and x86. Define MNIST_FORCE_SCALAR to
// force the portable scalar path.

#include <stddef.h>
#include <stdint.h>

#if !defined(MNIST_FORCE_SCALAR) && defined(__aarch64__) && defined(__ARM_NEON)
#define MNIST_S126_USE_NEON 1
#include <arm_neon.h>
#else
#define MNIST_S126_USE_NEON 0
#endif

namespace mnist::s126 {

struct alignas(64) Weights {
    alignas(16) float w0[6][4][12];
    alignas(16) float w1[6][4][12];
    alignas(16) float w2[6][4][12];
};

inline constexpr Weights kWeights = {
    // w0[6][4][12]
    {
        {
            {0.483317941f,0.887332857f,-0.8655231f,-0.18856357f,0.962383926f,-0.166644916f,-0.225630566f,0.988895535f,0.544589281f,-0.333427101f,0.0f,0.0f},
            {0.850903511f,0.970491707f,-0.0365019143f,-0.997397959f,0.994453251f,0.029453164f,0.9700858f,0.0389656276f,0.983283818f,0.576503515f,0.0f,0.0f},
            {0.920026064f,-0.594641984f,-0.0841070265f,-0.779563665f,-0.617326438f,0.985544086f,0.994983792f,0.129496023f,0.897334754f,-0.830649197f,0.0f,0.0f},
            {-0.890009344f,-0.366753429f,0.143911928f,-0.509780169f,0.925558448f,-0.994357109f,-0.670473516f,0.801953554f,0.079283908f,-0.0415817276f,0.0f,0.0f}
        },
        {
            {0.989358246f,0.920026064f,0.079518497f,-0.594641984f,0.927856326f,-0.0841070265f,0.623844385f,-0.779563665f,-0.763403237f,-0.617326438f,0.0f,0.0f},
            {-0.881798863f,-0.940670669f,0.975399971f,-0.969151855f,0.759375811f,0.924341202f,0.933455825f,-0.121573485f,0.878802836f,0.293800443f,0.0f,0.0f},
            {0.202149883f,-0.628388405f,-0.877735138f,0.998557627f,0.254336059f,0.905356765f,0.968486547f,-0.771220863f,-0.433567017f,0.996136904f,0.0f,0.0f},
            {0.868950844f,-0.965027809f,-0.721155345f,-0.253946453f,0.436472327f,-0.256424606f,-0.852453232f,0.93866837f,0.370234966f,0.879036129f,0.0f,0.0f}
        },
        {
            {-0.801134586f,0.685152352f,0.144838467f,0.298823833f,0.297035247f,0.588725388f,-0.202047974f,0.0459639654f,-0.998130143f,-0.836278558f,0.0f,0.0f},
            {-0.00885130931f,0.193502963f,-0.909673393f,0.00219242182f,0.0482146181f,0.872908771f,-0.976543486f,-0.998075843f,0.978895366f,0.983023286f,0.0f,0.0f},
            {-0.998345375f,-0.364799798f,-0.00833189767f,-0.928916216f,-0.670542717f,0.989226282f,0.555987358f,0.998569429f,-0.565614223f,-0.595839024f,0.0f,0.0f},
            {-0.0442125648f,0.987232983f,0.0786012858f,0.414728224f,-0.891319633f,0.578038216f,-0.0609350353f,0.991797626f,0.769230247f,-0.750517964f,0.0f,0.0f}
        },
        {
            {-0.942514479f,0.902477682f,-0.251027167f,0.203598663f,0.183872491f,0.200568795f,0.571852088f,0.658598304f,-0.983816147f,-0.7548967f,0.0f,0.0f},
            {-0.702407777f,0.277301937f,0.950937033f,0.93000859f,-0.618689418f,-0.551921904f,0.1160933f,-0.898479164f,-0.462316245f,-0.0271122996f,0.0f,0.0f},
            {0.926807165f,-0.66637224f,0.879304111f,0.996129274f,0.968482256f,-0.793755293f,0.648749769f,-0.848552465f,-0.747130394f,-0.410316259f,0.0f,0.0f},
            {0.656986594f,-0.953752637f,-0.536598384f,0.733333766f,-0.497484624f,0.482305169f,-0.372217774f,-0.454500437f,0.16039072f,0.903387904f,0.0f,0.0f}
        },
        {
            {-0.459903479f,-0.789638579f,0.908764541f,0.897057712f,-0.969451547f,0.593737185f,0.342228979f,-0.90085268f,0.115451843f,-0.983708382f,0.0f,0.0f},
            {0.609044015f,0.902581513f,0.853312135f,-0.494799256f,-0.636181176f,-0.738736153f,-0.330372036f,-0.227083638f,0.830299556f,-0.966778338f,0.0f,0.0f},
            {0.167355701f,-0.920155942f,0.977341712f,-0.644579887f,-0.147009149f,-0.129151553f,-0.953739643f,0.92568922f,0.121245675f,0.204531386f,0.0f,0.0f},
            {-0.85551995f,0.329620868f,-0.49191165f,-0.100317314f,-0.43442446f,0.965193272f,-0.435360581f,0.94465071f,0.165220737f,-0.256828487f,0.0f,0.0f}
        },
        {
            {0.806418419f,0.838549376f,-0.149106219f,0.926021516f,0.345710516f,0.814265132f,0.529650629f,0.927533209f,-0.972563207f,-0.00719486596f,0.0f,0.0f},
            {0.0353983045f,0.0258882064f,-0.759910822f,0.532253683f,-0.767265439f,-0.999974191f,0.590660393f,-0.809611201f,-0.974763215f,0.820700228f,0.0f,0.0f},
            {0.885924816f,-0.974303544f,0.826397717f,0.999316156f,0.970474303f,-0.941613376f,0.89458251f,-0.681370497f,0.159010202f,0.873552501f,0.0f,0.0f},
            {0.745113134f,-0.801224768f,-0.501679301f,-0.824654639f,0.884089053f,-0.565180302f,0.894212484f,0.28063485f,-0.927680433f,0.391420335f,0.0f,0.0f}
        }
    },
    // w1[6][4][12]
    {
        {
            {-0.587770641f,-0.952239931f,0.992578626f,0.672437131f,0.00715000555f,0.998856246f,0.191478327f,0.422801614f,-0.723717988f,0.0459170081f,0.0f,0.0f},
            {0.0707221702f,0.103289418f,-0.321882069f,-0.856771648f,-0.919640005f,-0.999980509f,0.437186211f,0.779818833f,0.318510532f,-0.657664537f,0.0f,0.0f},
            {-0.930094898f,0.981083274f,0.988974035f,-0.440656006f,-0.840636253f,0.999581397f,0.336572677f,-0.922667027f,-0.47024864f,-0.91245091f,0.0f,0.0f},
            {0.920026064f,-0.594641984f,-0.0841070265f,-0.779563665f,-0.617326438f,0.985544086f,0.994983792f,0.129496023f,0.897334754f,-0.830649197f,0.0f,0.0f}
        },
        {
            {-0.948282123f,-0.194183141f,0.624945641f,-0.0510776043f,0.999204278f,-0.842577636f,0.87088114f,-0.790060401f,0.247596711f,0.153040558f,0.0f,0.0f},
            {0.76255846f,-0.529133856f,0.935932219f,-0.0673401728f,-0.983596742f,-0.999994457f,0.0866878554f,-0.773836434f,-0.849811018f,0.956147313f,0.0f,0.0f},
            {0.999520183f,-0.72749418f,0.102645904f,0.997971952f,0.19121331f,0.779150128f,-0.324282497f,-0.29241392f,-0.841580629f,-0.820631623f,0.0f,0.0f},
            {-0.923458457f,0.637225986f,0.270029575f,0.998871982f,0.809682906f,-0.50623101f,-0.995351374f,0.904080629f,0.272656411f,0.999607861f,0.0f,0.0f}
        },
        {
            {-0.999755144f,0.346394956f,0.569042921f,0.953227043f,0.380738586f,0.486804873f,0.305804372f,-0.982809722f,-0.705281377f,-0.997929215f,0.0f,0.0f},
            {0.202149883f,-0.628388405f,-0.877735138f,0.998557627f,0.254336059f,0.905356765f,0.968486547f,-0.771220863f,-0.433567017f,0.996136904f,0.0f,0.0f},
            {-0.0442426763f,-0.987873018f,0.991517425f,0.979960799f,-0.0672824383f,-0.901610255f,0.872581005f,0.400295615f,-0.968724906f,-0.0623869002f,0.0f,0.0f},
            {0.363171369f,0.842381835f,0.133252069f,-0.00496267108f,-0.644018412f,0.956246734f,-0.520965874f,-0.762554646f,-0.983703613f,-0.710355282f,0.0f,0.0f}
        },
        {
            {0.945435345f,-0.893496335f,-0.988580942f,0.116675824f,0.7719993f,0.781333506f,0.51465565f,0.331446826f,0.235046417f,0.238289803f,0.0f,0.0f},
            {-0.0265511535f,0.983522415f,0.538375318f,0.176654354f,-0.748418748f,0.669946909f,-0.970950305f,-0.237042829f,0.087097995f,0.503309488f,0.0f,0.0f},
            {-0.756802499f,-0.287903309f,0.920026064f,-0.999208033f,-0.158533379f,-0.594641984f,-0.55993849f,0.692065477f,-0.0841070265f,0.330493152f,0.0f,0.0f},
            {0.123573124f,-0.444274724f,-0.346667409f,0.802086592f,-0.23341687f,0.997024417f,0.884644985f,0.691761434f,-0.97505641f,-0.995508134f,0.0f,0.0f}
        },
        {
            {0.379607737f,0.0699403584f,0.485182911f,-0.903542638f,-0.516717553f,-0.670481086f,-0.827982843f,-0.367015362f,0.738429427f,0.984710336f,0.0f,0.0f},
            {-0.750987232f,-0.404065222f,0.933493614f,0.313161075f,0.522542834f,-0.454823315f,0.79901135f,0.815575898f,0.99376452f,-0.904593945f,0.0f,0.0f},
            {-0.287903309f,-0.999208033f,-0.594641984f,0.692065477f,0.330493152f,-0.779563665f,-0.986198187f,-0.461986572f,0.985544086f,-0.405705005f,0.0f,0.0f},
            {0.806418419f,0.838549376f,-0.149106219f,0.926021516f,0.345710516f,0.814265132f,0.529650629f,0.927533209f,-0.972563207f,-0.00719486596f,0.0f,0.0f}
        },
        {
            {0.0530835874f,0.664738119f,0.986528933f,0.295722574f,-0.936580956f,0.138655588f,0.468737066f,0.999987185f,-0.61977303f,-0.267947435f,0.0f,0.0f},
            {0.270905793f,-0.985135913f,-0.992648184f,-0.252954155f,0.769031584f,-0.537649751f,0.18508479f,0.877563894f,-0.990755677f,-0.619882941f,0.0f,0.0f},
            {0.806418419f,0.838549376f,-0.149106219f,0.926021516f,0.345710516f,0.814265132f,0.529650629f,0.927533209f,-0.972563207f,-0.00719486596f,0.0f,0.0f},
            {0.498713166f,-0.761738777f,0.918012798f,-0.496172905f,0.487083972f,-0.692269266f,0.820936978f,-0.949978948f,-0.825943649f,-0.695692182f,0.0f,0.0f}
        }
    },
    // w2[6][4][12]
    {
        {
            {-0.459903479f,-0.789638579f,0.908764541f,0.897057712f,-0.969451547f,0.593737185f,0.342228979f,-0.90085268f,0.115451843f,-0.983708382f,0.0f,0.0f},
            {0.708680391f,-0.368771732f,-0.00173151703f,-0.311591804f,-0.991213322f,0.655750692f,-0.877001107f,-0.0181583036f,-0.984437585f,0.994427264f,0.0f,0.0f},
            {0.0177019257f,0.702515066f,0.280967504f,0.0350715816f,0.999626577f,-0.932952404f,-0.475744605f,0.174591959f,-0.991252899f,-0.443279684f,0.0f,0.0f},
            {0.986627579f,0.790285468f,0.259395987f,-0.881135762f,0.461081177f,-0.212031886f,0.993461668f,0.32742548f,-0.997737944f,-0.349149853f,0.0f,0.0f}
        },
        {
            {-0.890009344f,-0.366753429f,0.143911928f,-0.509780169f,0.925558448f,-0.994357109f,-0.670473516f,0.801953554f,0.079283908f,-0.0415817276f,0.0f,0.0f},
            {-0.923458457f,0.637225986f,0.270029575f,0.998871982f,0.809682906f,-0.50623101f,-0.995351374f,0.904080629f,0.272656411f,0.999607861f,0.0f,0.0f},
            {-0.38778165f,0.999765754f,0.0526482612f,-0.72349602f,0.826992035f,-0.698705792f,-0.994959176f,0.314792484f,0.167501017f,-0.783332527f,0.0f,0.0f},
            {0.795824111f,0.786285877f,-0.999929011f,-0.951684773f,0.813731134f,0.573428869f,0.784024656f,0.844592333f,0.940702438f,-0.0865644142f,0.0f,0.0f}
        },
        {
            {0.97262305f,-0.0663123503f,0.546051681f,0.241657391f,-0.783269405f,0.827915251f,-0.618130982f,0.906224549f,0.842713654f,0.891151607f,0.0f,0.0f},
            {0.25382337f,0.363592625f,0.99602288f,0.139904574f,-0.629962504f,-0.930993855f,0.979923308f,0.950897515f,-0.617319763f,-0.703249276f,0.0f,0.0f},
            {-0.475550175f,-0.882905304f,0.998500288f,0.961753726f,0.705447495f,-0.923389137f,-0.984020114f,0.21627973f,0.405096918f,-0.962915957f,0.0f,0.0f},
            {-0.558789074f,0.566306412f,0.888018072f,0.618910372f,0.995847702f,0.977964997f,0.935371518f,-0.621623278f,-0.99543339f,0.900346041f,0.0f,0.0f}
        },
        {
            {0.816760004f,0.478798896f,0.297685355f,0.862658918f,-0.997114182f,-0.155567572f,0.664315283f,-0.957398057f,-0.432088107f,0.258593082f,0.0f,0.0f},
            {-0.966117799f,0.976655662f,0.802084923f,0.226807609f,0.983762801f,0.0119470432f,0.665965199f,0.456188053f,-0.9987005f,0.37915206f,0.0f,0.0f},
            {-0.354910165f,-0.523478627f,-0.964838088f,0.808479726f,0.446679175f,0.0788767114f,0.299246192f,-0.308332294f,-0.549539745f,0.478286356f,0.0f,0.0f},
            {0.989358246f,0.920026064f,0.079518497f,-0.594641984f,0.927856326f,-0.0841070265f,0.623844385f,-0.779563665f,-0.763403237f,-0.617326438f,0.0f,0.0f}
        },
        {
            {-0.371404111f,-0.963473201f,0.662509084f,-0.976258695f,0.660337746f,-0.845734715f,-0.534910798f,0.814100742f,-0.342413574f,-0.760870278f,0.0f,0.0f},
            {0.656986594f,-0.953752637f,-0.536598384f,0.733333766f,-0.497484624f,0.482305169f,-0.372217774f,-0.454500437f,0.16039072f,0.903387904f,0.0f,0.0f},
            {-0.428182662f,-0.219337031f,-0.993479431f,-0.654320955f,0.167003989f,-0.399093658f,-0.97336483f,-0.239827812f,-0.812356174f,-0.980142534f,0.0f,0.0f},
            {0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}
        },
        {
            {-0.942524552f,-0.903526723f,0.747524321f,0.961016893f,0.981884003f,-0.657762766f,0.555941701f,-0.967540622f,0.484592408f,-0.825556099f,0.0f,0.0f},
            {-0.985146284f,-0.202592686f,0.574185193f,-0.957075596f,-0.228806838f,0.980907023f,-0.940585971f,-0.4830603f,-0.382287472f,0.684330404f,0.0f,0.0f},
            {-0.54402113f,-0.506365657f,0.826879561f,-0.305614382f,0.0357487984f,-0.349993497f,0.420547783f,0.931639016f,0.545843422f,-0.487506032f,0.0f,0.0f},
            {0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f,0.0f}
        }
    }
};

alignas(16) inline constexpr float kBcol[28][8] = {
    {0.0907839239f,0.180818081f,0.269358903f,0.355675161f,0.439053982f,0.518806756f,0.0f,0.0f},
    {0.180818081f,0.355675161f,0.518806756f,0.664834857f,0.788945436f,0.887046993f,0.0f,0.0f},
    {0.269358903f,0.518806756f,0.729904234f,0.887046993f,0.978618979f,0.997851253f,0.0f,0.0f},
    {0.355675161f,0.664834857f,0.887046993f,0.993250489f,0.969555974f,0.819062173f,0.0f,0.0f},
    {0.439053982f,0.788945436f,0.978618979f,0.969555974f,0.763596833f,0.402567476f,0.0f,0.0f},
    {0.518806756f,0.887046993f,0.997851253f,0.819062173f,0.402567476f,-0.130759105f,0.0f,0.0f},
    {0.594274759f,0.955905318f,0.943322003f,0.561450899f,-0.0402146801f,-0.626137197f,0.0f,0.0f},
    {0.664834857f,0.993250489f,0.819062173f,0.230412677f,-0.474830121f,-0.939799726f,0.0f,0.0f},
    {0.729904234f,0.997851253f,0.634257078f,-0.130759105f,-0.813017726f,-0.980716467f,0.0f,0.0f},
    {0.788945436f,0.969555974f,0.402567476f,-0.474830121f,-0.986098766f,-0.737012744f,0.0f,0.0f},
    {0.841470957f,0.909297407f,0.141120002f,-0.756802499f,-0.958924294f,-0.279415488f,0.0f,0.0f},
    {0.887046993f,0.819062173f,-0.130759105f,-0.939799726f,-0.737012744f,0.259272844f,0.0f,0.0f},
    {0.925297081f,0.701825023f,-0.392972469f,-0.999889255f,-0.365429699f,0.722715855f,0.0f,0.0f},
    {0.955905318f,0.561450899f,-0.626137197f,-0.929212511f,0.0803643018f,0.976414502f,0.0f,0.0f},
    {0.978618979f,0.402567476f,-0.813017726f,-0.737012744f,0.509838045f,0.946741164f,0.0f,0.0f},
    {0.993250489f,0.230412677f,-0.939799726f,-0.448425919f,0.835774601f,0.64230758f,0.0f,0.0f},
    {0.99967891f,0.0506618656f,-0.99711144f,-0.101193622f,0.991983175f,0.151465476f,0.0f,0.0f},
    {0.997851253f,-0.130759105f,-0.980716467f,0.259272844f,0.946741164f,-0.383334458f,0.0f,0.0f},
    {0.987782538f,-0.307869345f,-0.89182663f,0.585831463f,0.709236324f,-0.806884289f,0.0f,0.0f},
    {0.969555974f,-0.474830121f,-0.737012744f,0.835774601f,0.327700704f,-0.99626267f,0.0f,0.0f},
    {0.943322003f,-0.626137197f,-0.527718663f,0.976414502f,-0.120383896f,-0.896508753f,0.0f,0.0f},
    {0.909297407f,-0.756802499f,-0.279415488f,0.989358246f,-0.54402113f,-0.536572933f,0.0f,0.0f},
    {0.867763162f,-0.86251837f,-0.0104578435f,0.872913003f,-0.857179284f,-0.0209145434f,0.0f,0.0f},
    {0.819062173f,-0.939799726f,0.259272844f,0.64230758f,-0.99626267f,0.500813603f,0.0f,0.0f},
    {0.763596833f,-0.986098766f,0.509838045f,0.327700704f,-0.933026373f,0.877197146f,0.0f,0.0f},
    {0.701825023f,-0.999889255f,0.722715855f,-0.0297630969f,-0.680312395f,0.999003291f,0.0f,0.0f},
    {0.634257078f,-0.980716467f,0.88217032f,-0.383334458f,-0.289441526f,0.830881834f,0.0f,0.0f},
    {0.561450899f,-0.929212511f,0.976414502f,-0.686773062f,0.160208732f,0.421624392f,0.0f,0.0f}
};

alignas(16) inline constexpr float kBt4[28][4] = {
    {0.0907839239f,0.180818081f,0.269358903f,0.355675161f},
    {0.180818081f,0.355675161f,0.518806756f,0.664834857f},
    {0.269358903f,0.518806756f,0.729904234f,0.887046993f},
    {0.355675161f,0.664834857f,0.887046993f,0.993250489f},
    {0.439053982f,0.788945436f,0.978618979f,0.969555974f},
    {0.518806756f,0.887046993f,0.997851253f,0.819062173f},
    {0.594274759f,0.955905318f,0.943322003f,0.561450899f},
    {0.664834857f,0.993250489f,0.819062173f,0.230412677f},
    {0.729904234f,0.997851253f,0.634257078f,-0.130759105f},
    {0.788945436f,0.969555974f,0.402567476f,-0.474830121f},
    {0.841470957f,0.909297407f,0.141120002f,-0.756802499f},
    {0.887046993f,0.819062173f,-0.130759105f,-0.939799726f},
    {0.925297081f,0.701825023f,-0.392972469f,-0.999889255f},
    {0.955905318f,0.561450899f,-0.626137197f,-0.929212511f},
    {0.978618979f,0.402567476f,-0.813017726f,-0.737012744f},
    {0.993250489f,0.230412677f,-0.939799726f,-0.448425919f},
    {0.99967891f,0.0506618656f,-0.99711144f,-0.101193622f},
    {0.997851253f,-0.130759105f,-0.980716467f,0.259272844f},
    {0.987782538f,-0.307869345f,-0.89182663f,0.585831463f},
    {0.969555974f,-0.474830121f,-0.737012744f,0.835774601f},
    {0.943322003f,-0.626137197f,-0.527718663f,0.976414502f},
    {0.909297407f,-0.756802499f,-0.279415488f,0.989358246f},
    {0.867763162f,-0.86251837f,-0.0104578435f,0.872913003f},
    {0.819062173f,-0.939799726f,0.259272844f,0.64230758f},
    {0.763596833f,-0.986098766f,0.509838045f,0.327700704f},
    {0.701825023f,-0.999889255f,0.722715855f,-0.0297630969f},
    {0.634257078f,-0.980716467f,0.88217032f,-0.383334458f},
    {0.561450899f,-0.929212511f,0.976414502f,-0.686773062f}
};

namespace detail {

inline int fast_floor(double x) {
    int i = static_cast<int>(x);
    return i - (x < static_cast<double>(i));
}

inline int mod28(int sh) {
    if (static_cast<unsigned>(sh) < 28u) return sh;
    if (sh < 0) { sh += 28; if (sh >= 0) return sh; }
    else if (sh < 56) return sh - 28;
    int s = sh % 28;
    return (s < 0) ? (s + 28) : s;
}

#if MNIST_S126_USE_NEON

struct alignas(64) ShiftTables {
    alignas(16) uint8_t lo[28][16];
    alignas(16) uint8_t hi[28][16];
};

constexpr ShiftTables make_shift_tables() {
    ShiftTables T{};
    for (int s = 0; s < 28; ++s) {
        for (int c = 0; c < 16; ++c) T.lo[s][c] = static_cast<uint8_t>((c + s) % 28);
        for (int c = 0; c < 12; ++c) T.hi[s][c] = static_cast<uint8_t>((c + 16 + s) % 28);
        for (int c = 12; c < 16; ++c) T.hi[s][c] = 0xff;
    }
    return T;
}

inline constexpr ShiftTables kShift = make_shift_tables();

inline void col_bounds_from_neon(uint8x16_t or_lo, uint8x16_t or_hi, int& c_min, int& c_max) {
    uint64_t or0 = vgetq_lane_u64(vreinterpretq_u64_u8(or_lo), 0);
    uint64_t or1 = vgetq_lane_u64(vreinterpretq_u64_u8(or_lo), 1);
    uint64_t or2 = vgetq_lane_u64(vreinterpretq_u64_u8(or_hi), 0);
    uint32_t or3 = vgetq_lane_u32(vreinterpretq_u32_u8(or_hi), 2);
    if (or0) c_min = __builtin_ctzll(or0) >> 3;
    else if (or1) c_min = 8 + (__builtin_ctzll(or1) >> 3);
    else if (or2) c_min = 16 + (__builtin_ctzll(or2) >> 3);
    else c_min = 24 + (__builtin_ctz(or3) >> 3);
    if (or3) c_max = 27 - (__builtin_clz(or3) >> 3);
    else if (or2) c_max = 23 - (__builtin_clzll(or2) >> 3);
    else if (or1) c_max = 15 - (__builtin_clzll(or1) >> 3);
    else c_max = 7 - (__builtin_clzll(or0) >> 3);
}

#define MNIST_S126_SCORE(sa, sb, sc, fv, lane, wptr) \
    sa = vfmaq_laneq_f32(sa, vld1q_f32((wptr) + 0), (fv), (lane)); \
    sb = vfmaq_laneq_f32(sb, vld1q_f32((wptr) + 4), (fv), (lane)); \
    sc = vfmaq_laneq_f32(sc, vld1q_f32((wptr) + 8), (fv), (lane));

inline int predict_neon(const uint8_t* __restrict img, const Weights& __restrict W) {
    static constexpr int16_t kColW0[8] = {-14, -13, -12, -11, -10, -9, -8, -7};
    static constexpr int16_t kColW1[8] = {-6, -5, -4, -3, -2, -1, 0, 1};
    static constexpr int16_t kColW2[8] = {2, 3, 4, 5, 6, 7, 8, 9};
    static constexpr uint8_t kMask12[16] = {
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xff, 0xff, 0xff, 0xff, 0x00, 0x00, 0x00, 0x00
    };
    const int16x8_t cw0 = vld1q_s16(kColW0), cw1 = vld1q_s16(kColW1), cw2 = vld1q_s16(kColW2);
    const uint8x16_t mask12 = vld1q_u8(kMask12);

    uint32_t nz = 0;
    int r_min = 28, r_max = -1;
    int32_t skew_i = 0;
    for (int r = 0; r < 28; ++r) {
        const uint8_t* p = img + r * 28;
        uint8x16_t lo = vld1q_u8(p);
        uint8x16_t hi;
        if (r < 27) {
            hi = vandq_u8(vld1q_u8(p + 16), mask12);
        } else {
            uint8_t tail[16] = {};
            __builtin_memcpy(tail, p + 16, 12);
            hi = vld1q_u8(tail);
        }
        if (vmaxvq_u32(vreinterpretq_u32_u8(vorrq_u8(lo, hi))) == 0) continue;
        nz |= (1u << r);
        if (r_min == 28) r_min = r;
        r_max = r;

        int16x8_t v0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(lo)));
        int16x8_t v1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(lo)));
        int16x8_t v2 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(hi)));
        int16x8_t sum = vmlaq_s16(vmlaq_s16(vmulq_s16(v0, cw0), v1, cw1), v2, cw2);
        int32_t rd = vaddlvq_s16(sum);
        rd += static_cast<int32_t>(p[24]) * 10 + static_cast<int32_t>(p[25]) * 11
            + static_cast<int32_t>(p[26]) * 12 + static_cast<int32_t>(p[27]) * 13;
        skew_i += rd * (r - 14);
    }
    if (r_max < 0) return 0;

    const double skew_scale = static_cast<double>(skew_i) * 1e-6;
    alignas(16) uint8_t Y[28][32];
    uint8x16_t or_lo = vdupq_n_u8(0), or_hi = vdupq_n_u8(0);
    const int y_lo = (r_min > 2) ? (r_min - 2) : 0;
    const int y_hi = (r_max < 25) ? (r_max + 2) : 27;
    for (int r = y_lo; r <= y_hi; ++r) {
        if (!(nz & (1u << r))) {
            vst1q_u8(Y[r] + 0, vdupq_n_u8(0));
            vst1q_u8(Y[r] + 16, vdupq_n_u8(0));
            continue;
        }
        const int s = mod28(fast_floor(skew_scale * (r - 14)));
        const uint8_t* src = img + r * 28;
        uint8x16x2_t tbl;
        tbl.val[0] = vld1q_u8(src);
        if (r < 27) {
            tbl.val[1] = vld1q_u8(src + 16);
        } else {
            uint8_t tail[16] = {};
            __builtin_memcpy(tail, src + 16, 12);
            tbl.val[1] = vld1q_u8(tail);
        }
        uint8x16_t lo = vqtbl2q_u8(tbl, vld1q_u8(kShift.lo[s]));
        uint8x16_t hi = vqtbl2q_u8(tbl, vld1q_u8(kShift.hi[s]));
        vst1q_u8(Y[r] + 0, lo);
        vst1q_u8(Y[r] + 16, hi);
        or_lo = vorrq_u8(or_lo, lo);
        or_hi = vorrq_u8(or_hi, hi);
    }

    int c_min, c_max;
    col_bounds_from_neon(or_lo, or_hi, c_min, c_max);

    const int y28 = fast_floor(skew_scale * 14);
    const int y28_2 = y28 * 2;
    if (y28_2 != 0 && r_max < 25) {
        vst1q_u8(Y[26] + 0, vdupq_n_u8(0)); vst1q_u8(Y[26] + 16, vdupq_n_u8(0));
        vst1q_u8(Y[27] + 0, vdupq_n_u8(0)); vst1q_u8(Y[27] + 16, vdupq_n_u8(0));
    }

    const int j_lo = (r_min > 2) ? (r_min - 2) : 0;
    const int j_hi = (r_max < 25) ? r_max : 25;
    const int i_lo = (c_min > 2) ? (c_min - 2) : 0;
    const int i_hi = (c_max < 25) ? c_max : 25;
    const int i_vec_end = (i_hi <= 22) ? i_hi : 22;
    const bool has_c26 = (c_max >= 26);

    alignas(16) float32x4_t row_acc0[26], row_acc1[26], row_acc2[26];
    for (int j = j_lo; j <= j_hi; ++j) {
        const uint8_t* r0 = Y[j], *r1 = Y[j + 1], *r2 = Y[j + 2];
        float32x4_t acc0a = vdupq_n_f32(0), acc0b = vdupq_n_f32(0);
        float32x4_t acc1a = vdupq_n_f32(0), acc1b = vdupq_n_f32(0);
        float32x4_t acc2a = vdupq_n_f32(0), acc2b = vdupq_n_f32(0);
        int i = i_lo;
        for (; i <= i_vec_end; i += 4) {
            uint8x8_t u0 = vld1_u8(r0 + i), u1 = vld1_u8(r1 + i), u2 = vld1_u8(r2 + i);
            int16x8_t z1 = vreinterpretq_s16_u16(vaddl_u8(u0, u1));
            int16x4_t gx = vsub_s16(vget_low_s16(vextq_s16(z1, z1, 2)), vget_low_s16(z1));
            int16x8_t d20 = vreinterpretq_s16_u16(vsubl_u8(u2, u0));
            int16x4_t gy = vadd_s16(vget_low_s16(d20), vget_low_s16(vextq_s16(d20, d20, 1)));
            float32x4_t p0 = vcvtq_f32_s32(vmull_s16(gx, gx));
            float32x4_t p1 = vcvtq_f32_s32(vmull_s16(gx, gy));
            float32x4_t p2 = vcvtq_f32_s32(vmull_s16(gy, gy));
            float32x4_t b0 = vld1q_f32(kBt4[i + 0]), b1 = vld1q_f32(kBt4[i + 1]);
            acc0a = vfmaq_laneq_f32(acc0a, b0, p0, 0); acc0b = vfmaq_laneq_f32(acc0b, b1, p0, 1);
            acc1a = vfmaq_laneq_f32(acc1a, b0, p1, 0); acc1b = vfmaq_laneq_f32(acc1b, b1, p1, 1);
            acc2a = vfmaq_laneq_f32(acc2a, b0, p2, 0); acc2b = vfmaq_laneq_f32(acc2b, b1, p2, 1);
            b0 = vld1q_f32(kBt4[i + 2]); b1 = vld1q_f32(kBt4[i + 3]);
            acc0a = vfmaq_laneq_f32(acc0a, b0, p0, 2); acc0b = vfmaq_laneq_f32(acc0b, b1, p0, 3);
            acc1a = vfmaq_laneq_f32(acc1a, b0, p1, 2); acc1b = vfmaq_laneq_f32(acc1b, b1, p1, 3);
            acc2a = vfmaq_laneq_f32(acc2a, b0, p2, 2); acc2b = vfmaq_laneq_f32(acc2b, b1, p2, 3);
        }
        float32x4_t acc0 = vaddq_f32(acc0a, acc0b);
        float32x4_t acc1 = vaddq_f32(acc1a, acc1b);
        float32x4_t acc2 = vaddq_f32(acc2a, acc2b);
        if (__builtin_expect(i <= i_hi, 0)) {
            for (; i <= i_hi; ++i) {
                const float gx = static_cast<float>((r0[i + 2] + r1[i + 2]) - (r0[i] + r1[i]));
                const float gy = static_cast<float>((r2[i] + r2[i + 1]) - (r0[i] + r0[i + 1]));
                float32x4_t bt = vld1q_f32(kBt4[i]);
                acc0 = vfmaq_n_f32(acc0, bt, gx * gx); acc1 = vfmaq_n_f32(acc1, bt, gx * gy); acc2 = vfmaq_n_f32(acc2, bt, gy * gy);
            }
        }
        if (__builtin_expect(has_c26, 0)) {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const float gy = static_cast<float>((r2[26] + r2[27]) - (r0[26] + r0[27]));
            float32x4_t bt = vld1q_f32(kBt4[26]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx); acc1 = vfmaq_n_f32(acc1, bt, gx * gy); acc2 = vfmaq_n_f32(acc2, bt, gy * gy);
        }
        row_acc0[j] = acc0; row_acc1[j] = acc1; row_acc2[j] = acc2;
    }

    float32x4_t F0[6], F1[6], F2[6];
    for (int k = 0; k < 6; ++k) { F0[k] = vdupq_n_f32(0); F1[k] = vdupq_n_f32(0); F2[k] = vdupq_n_f32(0); }
    for (int j = j_lo; j <= j_hi; ++j) {
        float32x4_t a0 = row_acc0[j], a1 = row_acc1[j], a2 = row_acc2[j];
        float32x4_t b03 = vld1q_f32(kBcol[j]);
        float32x2_t b45 = vld1_f32(kBcol[j] + 4);
        F0[0] = vfmaq_laneq_f32(F0[0], a0, b03, 0); F0[1] = vfmaq_laneq_f32(F0[1], a0, b03, 1);
        F0[2] = vfmaq_laneq_f32(F0[2], a0, b03, 2); F0[3] = vfmaq_laneq_f32(F0[3], a0, b03, 3);
        F0[4] = vfmaq_lane_f32(F0[4], a0, b45, 0);  F0[5] = vfmaq_lane_f32(F0[5], a0, b45, 1);
        F1[0] = vfmaq_laneq_f32(F1[0], a1, b03, 0); F1[1] = vfmaq_laneq_f32(F1[1], a1, b03, 1);
        F1[2] = vfmaq_laneq_f32(F1[2], a1, b03, 2); F1[3] = vfmaq_laneq_f32(F1[3], a1, b03, 3);
        F1[4] = vfmaq_lane_f32(F1[4], a1, b45, 0);  F1[5] = vfmaq_lane_f32(F1[5], a1, b45, 1);
        F2[0] = vfmaq_laneq_f32(F2[0], a2, b03, 0); F2[1] = vfmaq_laneq_f32(F2[1], a2, b03, 1);
        F2[2] = vfmaq_laneq_f32(F2[2], a2, b03, 2); F2[3] = vfmaq_laneq_f32(F2[3], a2, b03, 3);
        F2[4] = vfmaq_lane_f32(F2[4], a2, b45, 0);  F2[5] = vfmaq_lane_f32(F2[5], a2, b45, 1);
    }
    if (__builtin_expect(y28_2 != 0 || r_max >= 26, 0)) {
        const uint8_t* r0 = Y[26], *r1 = Y[27];
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0), acc2 = vdupq_n_f32(0);
        for (int c = 0; c < 26; ++c) {
            const float gx = static_cast<float>((r0[c + 2] + r1[c + 2]) - (r0[c] + r1[c]));
            const float gy = static_cast<float>(y28_2 - (r0[c] + r0[c + 1]));
            float32x4_t bt = vld1q_f32(kBt4[c]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx); acc1 = vfmaq_n_f32(acc1, bt, gx * gy); acc2 = vfmaq_n_f32(acc2, bt, gy * gy);
        }
        {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const float gy = static_cast<float>(y28_2 - (r0[26] + r0[27]));
            float32x4_t bt = vld1q_f32(kBt4[26]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx); acc1 = vfmaq_n_f32(acc1, bt, gx * gy); acc2 = vfmaq_n_f32(acc2, bt, gy * gy);
        }
        for (int j2 = 0; j2 < 6; ++j2) {
            float bj = kBcol[26][j2];
            F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj); F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj); F2[j2] = vfmaq_n_f32(F2[j2], acc2, bj);
        }
    }
    if (__builtin_expect(y28_2 != 0 || r_max == 27, 0)) {
        const uint8_t* r0 = Y[27];
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        if (r_max == 27) {
            for (int c = i_lo; c <= i_hi; ++c) {
                const float gx = static_cast<float>(static_cast<int>(r0[c + 2]) - static_cast<int>(r0[c]));
                float32x4_t bt = vld1q_f32(kBt4[c]);
                acc0 = vfmaq_n_f32(acc0, bt, gx * gx);
                acc1 = vfmaq_n_f32(acc1, bt, gx);
            }
        }
        if (y28_2 != 0 || (r_max == 27 && has_c26)) {
            const float gx = static_cast<float>(r0[26] + r0[27] + y28_2);
            float32x4_t bt = vld1q_f32(kBt4[26]);
            acc0 = vfmaq_n_f32(acc0, bt, gx * gx);
            acc1 = vfmaq_n_f32(acc1, bt, gx);
        }
        for (int j2 = 0; j2 < 6; ++j2) {
            float bj = kBcol[27][j2];
            F0[j2] = vfmaq_n_f32(F0[j2], acc0, bj); F1[j2] = vfmaq_n_f32(F1[j2], acc1, bj);
        }
    }

    float32x4_t a0 = vdupq_n_f32(0), a1 = vdupq_n_f32(0), a2 = vdupq_n_f32(0);
    float32x4_t b0 = vdupq_n_f32(0), b1 = vdupq_n_f32(0), b2 = vdupq_n_f32(0);
    float32x4_t c0 = vdupq_n_f32(0), c1 = vdupq_n_f32(0), c2 = vdupq_n_f32(0);
    for (int j2 = 0; j2 < 6; ++j2) {
        MNIST_S126_SCORE(a0, a1, a2, F0[j2], 0, W.w0[j2][0]);
        MNIST_S126_SCORE(b0, b1, b2, F0[j2], 1, W.w0[j2][1]);
        MNIST_S126_SCORE(c0, c1, c2, F0[j2], 2, W.w0[j2][2]);
        MNIST_S126_SCORE(a0, a1, a2, F0[j2], 3, W.w0[j2][3]);

        MNIST_S126_SCORE(b0, b1, b2, F1[j2], 0, W.w1[j2][0]);
        MNIST_S126_SCORE(c0, c1, c2, F1[j2], 1, W.w1[j2][1]);
        MNIST_S126_SCORE(a0, a1, a2, F1[j2], 2, W.w1[j2][2]);
        MNIST_S126_SCORE(b0, b1, b2, F1[j2], 3, W.w1[j2][3]);

        MNIST_S126_SCORE(c0, c1, c2, F2[j2], 0, W.w2[j2][0]);
        MNIST_S126_SCORE(a0, a1, a2, F2[j2], 1, W.w2[j2][1]);
        MNIST_S126_SCORE(b0, b1, b2, F2[j2], 2, W.w2[j2][2]);
        if (j2 < 4) { MNIST_S126_SCORE(c0, c1, c2, F2[j2], 3, W.w2[j2][3]); }
    }
    alignas(16) float sc[12];
    vst1q_f32(sc + 0, vaddq_f32(a0, vaddq_f32(b0, c0)));
    vst1q_f32(sc + 4, vaddq_f32(a1, vaddq_f32(b1, c1)));
    vst1q_f32(sc + 8, vaddq_f32(a2, vaddq_f32(b2, c2)));
    int best = 0; float best_s = sc[0];
    for (int d = 1; d < 10; ++d) if (sc[d] > best_s) { best_s = sc[d]; best = d; }
    return best;
}

#undef MNIST_S126_SCORE

#else

// Portable scalar kernel (Cortex-M, ESP32, RISC-V, x86 — zero SIMD, zero libm, <2 KB stack).
inline int predict_scalar(const uint8_t* __restrict img, const Weights& __restrict W) {
    uint32_t nz = 0;
    int r_min = 28, r_max = -1;
    int32_t skew_i = 0;
    for (int r = 0; r < 28; ++r) {
        const uint8_t* p = img + r * 28;
        int32_t rd = 0;
        uint8_t row_or = 0;
        for (int c = 0; c < 28; ++c) {
            uint8_t v = p[c];
            row_or |= v;
            rd += static_cast<int32_t>(v) * (c - 14);
        }
        if (!row_or) continue;
        nz |= (1u << r);
        if (r_min == 28) r_min = r;
        r_max = r;
        skew_i += rd * (r - 14);
    }
    if (r_max < 0) return 0;

    const double skew_scale = static_cast<double>(skew_i) * 1e-6;
    uint8_t Y[28][28] = {};
    int c_min = 28, c_max = -1;
    const int y_lo = (r_min > 2) ? (r_min - 2) : 0;
    const int y_hi = (r_max < 25) ? (r_max + 2) : 27;
    for (int r = y_lo; r <= y_hi; ++r) {
        if (!(nz & (1u << r))) continue;
        const int s = mod28(fast_floor(skew_scale * (r - 14)));
        const uint8_t* src = img + r * 28;
        for (int c = 0; c < 28; ++c) {
            uint8_t v = src[(c + s) % 28];
            Y[r][c] = v;
            if (v) {
                if (c < c_min) c_min = c;
                if (c > c_max) c_max = c;
            }
        }
    }

    const int y28 = fast_floor(skew_scale * 14);
    const int y28_2 = y28 * 2;
    const int j_lo = (r_min > 2) ? (r_min - 2) : 0;
    const int j_hi = (r_max < 25) ? r_max : 25;
    const int i_lo = (c_min > 2) ? (c_min - 2) : 0;
    const int i_hi = (c_max < 25) ? c_max : 25;
    const bool has_c26 = (c_max >= 26);

    float F0[6][4] = {}, F1[6][4] = {}, F2[6][4] = {};

    for (int j = j_lo; j <= j_hi; ++j) {
        const uint8_t* r0 = Y[j], *r1 = Y[j + 1], *r2 = Y[j + 2];
        float acc0[4] = {}, acc1[4] = {}, acc2[4] = {};
        for (int i = i_lo; i <= i_hi; ++i) {
            const float gx = static_cast<float>((r0[i + 2] + r1[i + 2]) - (r0[i] + r1[i]));
            const float gy = static_cast<float>((r2[i] + r2[i + 1]) - (r0[i] + r0[i + 1]));
            const float p0 = gx * gx, p1 = gx * gy, p2 = gy * gy;
            const float* bt = kBt4[i];
            for (int k = 0; k < 4; ++k) {
                acc0[k] += bt[k] * p0; acc1[k] += bt[k] * p1; acc2[k] += bt[k] * p2;
            }
        }
        if (has_c26) {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const float gy = static_cast<float>((r2[26] + r2[27]) - (r0[26] + r0[27]));
            const float p0 = gx * gx, p1 = gx * gy, p2 = gy * gy;
            const float* bt = kBt4[26];
            for (int k = 0; k < 4; ++k) {
                acc0[k] += bt[k] * p0; acc1[k] += bt[k] * p1; acc2[k] += bt[k] * p2;
            }
        }
        for (int j2 = 0; j2 < 6; ++j2) {
            const float bj = kBcol[j][j2];
            for (int k = 0; k < 4; ++k) {
                F0[j2][k] += acc0[k] * bj; F1[j2][k] += acc1[k] * bj; F2[j2][k] += acc2[k] * bj;
            }
        }
    }

    if (y28_2 != 0 || r_max >= 26) {
        const uint8_t* r0 = Y[26], *r1 = Y[27];
        float acc0[4] = {}, acc1[4] = {}, acc2[4] = {};
        for (int c = 0; c < 26; ++c) {
            const float gx = static_cast<float>((r0[c + 2] + r1[c + 2]) - (r0[c] + r1[c]));
            const float gy = static_cast<float>(y28_2 - (r0[c] + r0[c + 1]));
            const float p0 = gx * gx, p1 = gx * gy, p2 = gy * gy;
            const float* bt = kBt4[c];
            for (int k = 0; k < 4; ++k) {
                acc0[k] += bt[k] * p0; acc1[k] += bt[k] * p1; acc2[k] += bt[k] * p2;
            }
        }
        {
            const float gx = static_cast<float>(r0[26] + r1[26] + r0[27] + r1[27]);
            const float gy = static_cast<float>(y28_2 - (r0[26] + r0[27]));
            const float p0 = gx * gx, p1 = gx * gy, p2 = gy * gy;
            const float* bt = kBt4[26];
            for (int k = 0; k < 4; ++k) {
                acc0[k] += bt[k] * p0; acc1[k] += bt[k] * p1; acc2[k] += bt[k] * p2;
            }
        }
        for (int j2 = 0; j2 < 6; ++j2) {
            const float bj = kBcol[26][j2];
            for (int k = 0; k < 4; ++k) {
                F0[j2][k] += acc0[k] * bj; F1[j2][k] += acc1[k] * bj; F2[j2][k] += acc2[k] * bj;
            }
        }
    }

    if (y28_2 != 0 || r_max == 27) {
        const uint8_t* r0 = Y[27];
        float acc0[4] = {}, acc1[4] = {};
        if (r_max == 27) {
            for (int c = i_lo; c <= i_hi; ++c) {
                const float gx = static_cast<float>(static_cast<int>(r0[c + 2]) - static_cast<int>(r0[c]));
                const float* bt = kBt4[c];
                for (int k = 0; k < 4; ++k) {
                    acc0[k] += bt[k] * (gx * gx); acc1[k] += bt[k] * gx;
                }
            }
        }
        if (y28_2 != 0 || (r_max == 27 && has_c26)) {
            const float gx = static_cast<float>(r0[26] + r0[27] + y28_2);
            const float* bt = kBt4[26];
            for (int k = 0; k < 4; ++k) {
                acc0[k] += bt[k] * (gx * gx); acc1[k] += bt[k] * gx;
            }
        }
        for (int j2 = 0; j2 < 6; ++j2) {
            const float bj = kBcol[27][j2];
            for (int k = 0; k < 4; ++k) {
                F0[j2][k] += acc0[k] * bj; F1[j2][k] += acc1[k] * bj;
            }
        }
    }

    float sc[10] = {};
    for (int j2 = 0; j2 < 6; ++j2) {
        for (int j1 = 0; j1 < 4; ++j1) {
            const float f0 = F0[j2][j1], f1 = F1[j2][j1];
            const float* w0 = W.w0[j2][j1];
            const float* w1 = W.w1[j2][j1];
            for (int d = 0; d < 10; ++d) sc[d] += f0 * w0[d] + f1 * w1[d];
            if (j1 < 3 || j2 < 4) {
                const float f2 = F2[j2][j1];
                const float* w2 = W.w2[j2][j1];
                for (int d = 0; d < 10; ++d) sc[d] += f2 * w2[d];
            }
        }
    }

    int best = 0; float best_s = sc[0];
    for (int d = 1; d < 10; ++d) if (sc[d] > best_s) { best_s = sc[d]; best = d; }
    return best;
}

#endif

} // namespace detail

// Classify a single 28x28 grayscale MNIST image (row-major uint8[784]). Returns 0..9.
inline int predict(const uint8_t* __restrict img, const Weights& __restrict W = kWeights) {
#if MNIST_S126_USE_NEON
    return detail::predict_neon(img, W);
#else
    return detail::predict_scalar(img, W);
#endif
}

} // namespace mnist::s126
