// Photopolymerization kinetics with FP64 exponential range reduction.
const double LN2=0.693147180559945309417232121458lf;
const double LN10=2.302585092994045684017991454684lf;
const double RGAS=8.31446261815324lf;
layout(std430,binding=0) readonly buffer Parameters { double constants[]; };
layout(std430,binding=1) coherent buffer State { double state[]; };
layout(std430,binding=2) coherent buffer Diffusivity { double diffusion[]; };
layout(std430,binding=3) readonly buffer Light { float light[]; };
layout(std430,binding=4) readonly buffer Mask { uint mask[]; };
layout(std430,binding=5) coherent buffer Status { uint status[]; };
uniform int count, thermal;
uniform double initialTemperature, stepSize, tolerance, intensityScale;
uniform int maxIterations;
uniform ivec3 shape; // z,y,x
uniform dvec3 spacing;
uniform double inverseInitialFreeVolume;
double p(int i) { return constants[i]; }
double cell(int i,int k) { return state[k*count+i]; }
int groupIndex() { return int(gl_WorkGroupID.x+gl_WorkGroupID.y*gl_NumWorkGroups.x); }
double exp64_reference(double x) {
    // Exact zero avoids polynomial work for zero activation energies.
    if(x==0.0lf) return 1.0lf;
    x=clamp(x,-600.0lf,600.0lf);
    int n=int(floor(x/LN2+0.5lf));
    precise double r=x-double(n)*LN2;
    // Degree-14 Taylor polynomial on [-ln(2)/2, ln(2)/2].
    // Unrolled FP64 Horner evaluation has no recurrence divisions or FP32 casts.
    // The omitted-term bound is <1.36e-19; rounding is checked separately.
    precise double result=1.14707455977297247138516979786821e-11lf;
    result=result*r+1.60590438368216145993923771701549e-10lf;
    result=result*r+2.08767569878680989792100903212014e-9lf;
    result=result*r+2.50521083854417187750521083854417e-8lf;
    result=result*r+2.75573192239858906525573192239859e-7lf;
    result=result*r+2.75573192239858906525573192239859e-6lf;
    result=result*r+2.48015873015873015873015873015873e-5lf;
    result=result*r+1.98412698412698412698412698412698e-4lf;
    result=result*r+1.38888888888888888888888888888889e-3lf;
    result=result*r+8.33333333333333333333333333333333e-3lf;
    result=result*r+4.16666666666666666666666666666667e-2lf;
    result=result*r+1.66666666666666666666666666666667e-1lf;
    result=result*r+0.5lf;
    result=result*r+1.0lf;
    result=result*r+1.0lf;
    precise double power=packDouble2x32(uvec2(0u,uint(n+1023)<<20));
    return result*power;
}
// 64-bin FP64 range reduction. Sixth-degree polynomial on +/- ln(2)/128.
// No FP32 exponentials or single-precision chemical states are used.
const double EXP_TABLE[65]=double[65](
    0.70710678118654757lf,
    0.71480666919598501lf,
    0.72259040348852333lf,
    0.73045889709032352lf,
    0.73841307296974967lf,
    0.74645386414563242lf,
    0.75458221379671142lf,
    0.7627990753722691lf,
    0.77110541270397048lf,
    0.77950220011891846lf,
    0.78799042255394325lf,
    0.7965710756711335lf,
    0.80524516597462714lf,
    0.81401371092867392lf,
    0.82287773907698247lf,
    0.83183829016336819lf,
    0.8408964152537145lf,
    0.85005317685926174lf,
    0.85930964906123897lf,
    0.86866691763685311lf,
    0.87812608018664973lf,
    0.88768824626326059lf,
    0.89735453750155358lf,
    0.90712608775019943lf,
    0.91700404320467122lf,
    0.92698956254169274lf,
    0.93708381705514998lf,
    0.9472879907934828lf,
    0.9576032806985737lf,
    0.96803089674614717lf,
    0.97857206208770009lf,
    0.98922801319397546lf,
    1.0lf,
    1.0108892860517005lf,
    1.0218971486541166lf,
    1.0330248790212284lf,
    1.0442737824274138lf,
    1.0556451783605572lf,
    1.0671404006768237lf,
    1.0787607977571199lf,
    1.0905077326652577lf,
    1.1023825833078409lf,
    1.1143867425958924lf,
    1.1265216186082418lf,
    1.1387886347566916lf,
    1.1511892299529827lf,
    1.1637248587775775lf,
    1.1763969916502812lf,
    1.189207115002721lf,
    1.2021567314527031lf,
    1.215247359980469lf,
    1.22848053610687lf,
    1.241857812073484lf,
    1.2553807570246911lf,
    1.2690509571917332lf,
    1.2828700160787783lf,
    1.2968395546510096lf,
    1.3109612115247644lf,
    1.3252366431597413lf,
    1.3396675240533029lf,
    1.3542555469368927lf,
    1.3690024229745907lf,
    1.383909881963832lf,
    1.3989796725383112lf,
    1.4142135623730949lf);
double exp64(double x) {
    if(x==0.0lf) return 1.0lf;
    x=clamp(x,-600.0lf,600.0lf);
    int n=int(floor(x*1.4426950408889634074lf+0.5lf));
    precise double rem=x-double(n)*LN2;
    int k=clamp(int(floor(rem*92.332482616893656768lf+0.5lf)),-32,32);
    precise double v=rem-double(k)*0.010830424696249145460lf;
    precise double e=1.0lf/720.0lf;
    e=e*v+1.0lf/120.0lf;e=e*v+1.0lf/24.0lf;
    e=e*v+1.0lf/6.0lf;e=e*v+0.5lf;e=e*v+1.0lf;e=e*v+1.0lf;
    precise double power=packDouble2x32(uvec2(0u,uint(n+1023)<<20));
    return (EXP_TABLE[k+32]*e)*power;
}

double beer_cell_factor(double tau) {
    if(tau<1e-5lf) return 1.0lf-tau/2.0lf+tau*tau/6.0lf-tau*tau*tau/24.0lf+tau*tau*tau*tau/120.0lf;
    return (1.0lf-exp64(-tau))/tau;
}
double free_volume(double M,double T) {
    precise double m=clamp(M,0.0lf,p(0));
    precise double phi=m/(m+(p(21)/p(22))*(p(0)-m));
    return max((0.025lf+p(17)*(T-p(19)))*phi+(0.025lf+p(18)*(T-p(20)))*(1.0lf-phi),1e-10lf);
}
void rates(double M,double T,out double kp,out double kt,out double kz) {
    precise double f=free_volume(M,T);
#ifdef ZERO_ACTIVATION
    precise double invf=1.0lf/f;
    kp=p(3)/(1.0lf+exp64(p(8)*(invf-1.0lf/p(10))));
    precise double a=p(12)*kp*max(M,0.0lf)/p(4)+exp64(-p(9)*(invf-1.0lf/p(11)));
    kt=p(4)*a/(1.0lf+a);kz=p(5);
#else
    precise double d=(1.0lf/T-1.0lf/p(16))/RGAS;
    precise double kpb=p(3)*exp64(-p(13)*d), ktb=p(4)*exp64(-p(14)*d);
    kz=p(5)*exp64(-p(15)*d);
    precise double invp=1.0lf/p(10)+p(13)/(p(8)*RGAS)*(1.0lf/T-1.0lf/p(16));
    precise double invt=1.0lf/p(11)+p(14)/(p(9)*RGAS)*(1.0lf/T-1.0lf/p(16));
    kp=kpb/(1.0lf+exp64(p(8)*(1.0lf/f-invp)));
    precise double a=p(12)*kp*max(M,0.0lf)/ktb+exp64(-p(9)*(1.0lf/f-invt));
    kt=ktb*a/(1.0lf+a);
#endif
}
double diffusivity(double M,double T) {
    return p(23)*exp64(-p(24)*(1.0lf/free_volume(M,T)-inverseInitialFreeVolume));
}
double harmonic(double a,double b) { return a+b>0.0lf?2.0lf*a*b/(a+b):0.0lf; }
void radical_root(double Rn,double Zn,double source,double kt,double kz,double h,inout double R,out double Z) {
    precise double s=Rn+h*source;
    if(s==0.0lf) { R=0.0lf; Z=Zn; return; }
    precise double lo=0.0lf,hi=s,b=1.0lf+h*kz*Zn;
    if(!(R>lo && R<hi)) R=2.0lf*s/(b+sqrt(b*b+8.0lf*h*kt*s));
    for(int k=0;k<80;k++) {
        precise double d=1.0lf+h*kz*R;
        precise double F=R-s+h*kz*R*Zn/d+2.0lf*h*kt*R*R;
        if(abs(F)<=2e-13lf*max(s,1e-30lf)) break;
        if(F>0.0lf) hi=R; else lo=R;
        precise double derivative=1.0lf+h*kz*Zn/(d*d)+4.0lf*h*kt*R;
        precise double trial=R-F/derivative;
        R=trial>lo&&trial<hi?trial:0.5lf*(lo+hi);
    }
    Z=Zn/(1.0lf+h*kz*R);
}
