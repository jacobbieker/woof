GD_DEVICE void gd_column_one(GDTable *table,float *f,int *ints,GDScratch *work,int longwave=1,int shortwave=1) {
 GDClock clock={0.0f,0.0f,0.0f,0.0f};
 ints[5]=longwave;ints[6]=longwave?0:shortwave;
 etara_(f+0,f+1,f+1026,f+2051,f+3076,f+4101,f+5126,f+5127,f+6152,f+7177,f+8202,f+9227,f+10252,f+11277,f+12302,f+13327,f+14352,f+14353,f+14354,f+14355,f+14356,f+14357,f+14358,f+14359,f+14360,f+14361,f+14362,f+14363,f+14364,f+14365,f+14366,f+14367,f+14368,f+14369,f+14370,f+14371,ints+0,ints+1,ints+2,f+14372,f+14373,ints+3,ints+4,ints+5,ints+6,f+14374,f+14375,f+14376,f+14377,ints+7,f+14378,ints+8,ints+9,ints+10,ints+11,ints+12,ints+13,ints+14,ints+15,ints+16,ints+17,ints+18,ints+19,ints+20,ints+21,ints+22,ints+23,ints+24,ints+25,ints+26,table,&clock,work);
 if(!(longwave&&shortwave))return;
 ints[6]=1;
 etara_(f+0,f+1,f+1026,f+2051,f+3076,f+4101,f+5126,f+5127,f+6152,f+7177,f+8202,f+9227,f+10252,f+11277,f+12302,f+13327,f+14352,f+14353,f+14354,f+14355,f+14356,f+14357,f+14358,f+14359,f+14360,f+14361,f+14362,f+14363,f+14364,f+14365,f+14366,f+14367,f+14368,f+14369,f+14370,f+14371,ints+0,ints+1,ints+2,f+14372,f+14373,ints+3,ints+4,ints+5,ints+6,f+14374,f+14375,f+14376,f+14377,ints+7,f+14378,ints+8,ints+9,ints+10,ints+11,ints+12,ints+13,ints+14,ints+15,ints+16,ints+17,ints+18,ints+19,ints+20,ints+21,ints+22,ints+23,ints+24,ints+25,ints+26,table,&clock,work);
}
#ifndef GD_HOST_DIAGNOSTIC
extern "C" __global__ void gd_radiation_columns(GDTable *table,float *floats,int *integers,GDScratch *work,int ncol) {
 int c=blockIdx.x*blockDim.x+threadIdx.x;
 if(c<ncol)gd_column_one(table,floats+(size_t)c*14379,integers+(size_t)c*27,work+c);
}

extern "C" __global__ void gd_radiation_columns_pooled(GDTable *table,float *floats,int *integers,GDScratch *work,int ncol,int slots,int longwave,int shortwave) {
 int slot=blockIdx.x*blockDim.x+threadIdx.x;
 if(slot>=slots)return;
 for(int c=slot;c<ncol;c+=slots)
  gd_column_one(table,floats+(size_t)c*14379,integers+(size_t)c*27,work+slot,longwave,shortwave);
}
extern "C" __global__ void gd_radiation_call(GDTable *table,float *floats,int *integers,GDScratch *scratch,GDClock *clocks,int ncol) {
 int c=blockIdx.x*blockDim.x+threadIdx.x;
 if(c>=ncol)return;
 float *f=floats+(size_t)c*14379;int *ints=integers+(size_t)c*27;
 GDScratch *work=scratch+c;GDClock &clock=clocks[c];
 etara_(f+0,f+1,f+1026,f+2051,f+3076,f+4101,f+5126,f+5127,f+6152,f+7177,f+8202,f+9227,f+10252,f+11277,f+12302,f+13327,f+14352,f+14353,f+14354,f+14355,f+14356,f+14357,f+14358,f+14359,f+14360,f+14361,f+14362,f+14363,f+14364,f+14365,f+14366,f+14367,f+14368,f+14369,f+14370,f+14371,ints+0,ints+1,ints+2,f+14372,f+14373,ints+3,ints+4,ints+5,ints+6,f+14374,f+14375,f+14376,f+14377,ints+7,f+14378,ints+8,ints+9,ints+10,ints+11,ints+12,ints+13,ints+14,ints+15,ints+16,ints+17,ints+18,ints+19,ints+20,ints+21,ints+22,ints+23,ints+24,ints+25,ints+26,table,&clock,work);
}
#endif
