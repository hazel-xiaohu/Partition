#include <stdio.h>
#include <stdlib.h>
#include "superlu_ddefs.h"

int main(int argc,char **argv){
  if(argc!=3){fprintf(stderr,"usage: %s input.rb output.mtx\n",argv[0]);return 2;}
  FILE *in=fopen(argv[1],"r");if(!in){perror("input");return 3;}
  int_t m=0,n=0,nnz=0,*rowind=NULL,*colptr=NULL;double *values=NULL;
  dreadrb_dist(0,in,&m,&n,&nnz,&values,&rowind,&colptr);fclose(in);
  FILE *out=fopen(argv[2],"w");if(!out){perror("output");return 4;}
  fprintf(out,"%%%%MatrixMarket matrix coordinate real general\n");
  fprintf(out,"%% converted by SuperLU_DIST dreadhb_dist; symmetric input expanded\n");
  fprintf(out,IFMT " " IFMT " " IFMT "\n",m,n,nnz);
  for(int_t col=0;col<n;col++)for(int_t p=colptr[col];p<colptr[col+1];p++)
    fprintf(out,IFMT " " IFMT " %.17g\n",rowind[p]+1,col+1,values[p]);
  fclose(out);SUPERLU_FREE(values);SUPERLU_FREE(rowind);SUPERLU_FREE(colptr);return 0;
}
