#ifndef PANGULU_SYMBOLIC_H

#define PANGULU_SYMBOLIC_H

#define MAX_SLAB_PER_BLOCK 8
#define SLAB_SIZE 2048

void
at_plus_a_dist(
	       const int_32t n,    /* number of columns in matrix A. */
	       const int_t nz,   /* number of nonzeros in matrix A */
	       int_t *colptr,    /* column pointer of size n+1 for matrix A. */
	       int_32t *rowind,    /* row indices of size nz for matrix A. */
	       int_t *bnz,       /* out - on exit, returns the actual number of
				    nonzeros in matrix A'+A. */
	       int_t **b_colptr, /* out - size n+1 */
	       int_32t **b_rowind  /* out - size *bnz */
	       )
{

    register int_32t i, j, k, col; 
    register int_t num_nz;
    int_t *t_colptr;
    int_32t *t_rowind; /* a column oriented form of T = A' */
    int_32t *marker;

    marker = (int_32t*)malloc( n * sizeof(int_32t));
    t_colptr = (int_t*)malloc( (n+1) * sizeof(int_t));
    t_rowind = (int_32t*)malloc( nz * sizeof(int_32t));

    /* Get counts of each column of T, and set up column pointers */
    for (i = 0; i < n; ++i) marker[i] = 0;
    for (j = 0; j < n; ++j) {
	for (i = colptr[j]; i < colptr[j+1]; ++i)
	    ++marker[rowind[i]]; //知道了每一行的元素数
    }

    t_colptr[0] = 0;
    for (i = 0; i < n; ++i) {
	t_colptr[i+1] = t_colptr[i] + marker[i];//做累加操作
	marker[i] = t_colptr[i];//使marker也与t_colptr相同
    }

    /* Transpose the matrix from A to T */
    for (j = 0; j < n; ++j) {
	for (i = colptr[j]; i < colptr[j+1]; ++i) {
	    col = rowind[i];
	    t_rowind[marker[col]] = j;
	    ++marker[col]; //插空往里面塞t_rowind
	}
    }
	//至此csc 转变为 csr

    /* ----------------------------------------------------------------
       compute B = A + T, where column j of B is:

       Struct (B_*j) = Struct (A_*k) UNION Struct (T_*k)

       do not include the diagonal entry
       ---------------------------------------------------------------- */

    /* Zero the diagonal flag */
    for (i = 0; i < n; ++i) marker[i] = -1;

    /* First pass determines number of nonzeros in B */
    num_nz = 0;
    for (j = 0; j < n; ++j) {
	/* Flag the diagonal so it's not included in the B matrix */
	//marker[j] = j;

	/* Add pattern of column A_*k to B_*j */
	for (i = colptr[j]; i < colptr[j+1]; ++i) {
	    k = rowind[i];
	    if ( marker[k] != j ) {
		marker[k] = j;
		++num_nz;
	    }
	}

	/* Add pattern of column T_*k to B_*j */
	for (i = t_colptr[j]; i < t_colptr[j+1]; ++i) {
	    k = t_rowind[i];
	    if ( marker[k] != j ) {
		marker[k] = j;
		++num_nz;
	    }
	}
    }
    *bnz = num_nz;


    /* Allocate storage for A+A' */
    *b_colptr = (int_t*)malloc( (n+1) * sizeof(int_t));
    *b_rowind = (int_32t*)malloc( *bnz * sizeof(int_32t));

    
    /* Zero the diagonal flag */
    for (i = 0; i < n; ++i) marker[i] = -1;
    
    /* Compute each column of B, one at a time */
    num_nz = 0;
    for (j = 0; j < n; ++j) {
	(*b_colptr)[j] = num_nz;
	
	/* Flag the diagonal so it's not included in the B matrix */
	//marker[j] = j;

	/* Add pattern of column A_*k to B_*j */
	for (i = colptr[j]; i < colptr[j+1]; ++i) {
	    k = rowind[i];
	    if ( marker[k] != j ) {
		marker[k] = j;
		(*b_rowind)[num_nz++] = k;
	    }
	}

	/* Add pattern of column T_*k to B_*j */
	for (i = t_colptr[j]; i < t_colptr[j+1]; ++i) {
	    k = t_rowind[i];
	    if ( marker[k] != j ) {
		marker[k] = j;
		(*b_rowind)[num_nz++] = k;
	    }
	}
    }
    (*b_colptr)[n] = num_nz;
       
    free(marker);
    free(t_colptr);
    free(t_rowind);
} /* at_plus_a_dist */

typedef struct node{
	int_t value;
	struct node *next;
}node;
void add_prune(node *prune,node *prune_next,int_t num,int_t num_value,int_t p)
{
    prune[num].value++;
    prune_next[p].value=num_value;
    prune_next[p].next=NULL;
    node *p2=&prune[num];
   for(;;)
   {
        if(p2->next==NULL)
        {
            break;
        }
        p2=p2->next;
   }
   p2->next= &prune_next[p];
}

void fill_in_sym_prune(int_t n,int_t nnz,int_32t *ai, int_t *ap,int_t **L_rowpointer,int_32t **L_columnindex,int_t **U_rowpointer,int_32t **U_columnindex,pangulu_partition_symbolic_cache *partition_cache)
{

    struct timeval GET_TIME_START;
    pangulu_time_check_begin(&GET_TIME_START);

    int_t relloc_zjq=nnz;
    int_32t  *L_r_idx=(int_32t*)malloc(relloc_zjq*sizeof(int_32t));//include diagonal
    int_t  *L_c_ptr= (int_t*)malloc((n+1)*sizeof(int_t));
    L_c_ptr[0]=0;

    node *prune=(node*)malloc(n*sizeof(node));
    node *prune_next=(node*)malloc(n*sizeof(node));
    node *p1;

    int_t *work_space = (int_t*)malloc(n*sizeof(int_t));
    for(int_t i = 0;i<n;i++)
    {
        work_space[i]=-1;
        prune[i].value=0;
        prune[i].next=NULL;
        prune_next[i].value=-1;
        prune_next[i].next=NULL;
    }
    int_t L_maxsize=relloc_zjq;
    int_t L_size=0;//record quantity

    int_t row=-1;
    int_t num_merge=0;
    int_t *merge=(int_t*)malloc(n*sizeof(int_t));
    int_t p=0;
        //printf("into loop from 0 to n-1\n");
        for (int_32t i = 0; i < n; i++)
        {
        

            int_32t n_rows=ap[i+1]-ap[i];// 第i列的元素个数

            for(int_32t k=0;k<n_rows;k++)
            {
                
                row = (ai+ap[i])[k];//遍历这一列
                if(row >= i)
                {
                    work_space[row]=i;
                    L_r_idx[L_size]=row;
                    L_size++;
                    if(L_size >= L_maxsize-100)
                    {
                        //printf("plus L\n");
                        L_r_idx=(int_32t*)realloc(L_r_idx,(L_maxsize+relloc_zjq)*sizeof(int_32t));
                        L_maxsize=L_maxsize+relloc_zjq;
                    }

                }
            }

            num_merge=prune[i].value;
             p1 = &prune[i];
            for(int_t k=0;;k++)
            {
                if(p1->next==NULL)
                break;
                p1=p1->next;
                merge[k]=p1->value;
            }
            for(int_t k=0;k<num_merge;k++)
            {
                row=merge[k];
                // 
                int_t min=L_c_ptr[row];
                int_t max=L_c_ptr[row+1];
                for(int_t j=min;j<max;j++)
                {
                    int_t crow=L_r_idx[j];

                    if(crow>i&&work_space[crow]!=i)
                    {
                        work_space[crow]=i;
                        L_r_idx[L_size]=crow;
                        L_size++;
                        if(L_size >= L_maxsize-100)
                        {
                            //printf("plus L\n");
                            L_r_idx=(int_32t*)realloc(L_r_idx,(L_maxsize+relloc_zjq)*sizeof(int_32t));
                            L_maxsize=L_maxsize+relloc_zjq;
                        }
                    }
                    
                }
            }
            // printf("\n");
            L_c_ptr[i+1]=L_size;

            if(L_c_ptr[i+1]-L_c_ptr[i]>1)
            {
                int_t todo_prune=n+1;
                for(int_t k=L_c_ptr[i];k<L_c_ptr[i+1];k++)
                {
                    if(todo_prune>L_r_idx[k]&&L_r_idx[k]>i)
                    todo_prune=L_r_idx[k];
                }
                //printf("%d %d\n",i,todo_prune);
                add_prune(prune,prune_next,todo_prune,i,p);
                p++;
            }
            
            
        }
        
        free(prune);
        free(prune_next);
        double symbolic_time=pangulu_time_check_end(&GET_TIME_START);
        SYMBOLIC_NNZ=L_size*2-n;
        if (pangulu_log_verbose()) printf("Symbolic L + U NNZ = %ld\n",L_size*2-n);
        if (pangulu_log_verbose()) printf("the symbolic time is %lf s\n",symbolic_time);

        int_t  *U_c_ptr=NULL;
        int_32t  *U_r_idx=NULL;
        

#ifdef READ_BINARY_BLOCK

    int_t block_matrix_length = strlen(block_matrix_name);

    int_t NB=pangulu_select_NB(n,L_size*2-n);
    char matrix_location[10] = "_00000/";
    int_t now = 10000;
    int_t now_NB = NB;
    for (int_t i = 0; i < 4; i++)
    {
        matrix_location[i + 1] = (now_NB / now) + '0';
        now_NB = now_NB % now;
        now /= 10;
    }
    strcpy(block_matrix_name + block_matrix_length - 4, matrix_location);

        int block_flag = access(block_matrix_name, F_OK);
        printf("%s\n",block_matrix_name);
        if ((block_flag == -1))
        {
#endif
           
        pangulu_sort_pangulu_matrix(n,L_c_ptr,L_r_idx);
        pangulu_partition_symbolic_cache_init(partition_cache,(int)n,SLAB_SIZE,L_size);
        *L_rowpointer=L_c_ptr;
        *L_columnindex=L_r_idx;
        
        U_c_ptr= (int_t*)malloc((n+1)*sizeof(int_t));
        U_r_idx=(int_32t*)malloc(L_c_ptr[n]*sizeof(int_32t));//include diagonal
        
        for(int_t i=0;i<n+1;i++){
            U_c_ptr[i]=0;
        }
        for(int_t i=0;i<n;i++){
            for(int_t j=L_c_ptr[i];j<L_c_ptr[i+1];j++){
                /* Reuse U=L^T construction traversal to generate caches. */
                pangulu_partition_symbolic_cache_add_l_entry(partition_cache,(int)i,(int)L_r_idx[j]);
                if(L_r_idx[j]!=i){
                    U_c_ptr[L_r_idx[j]+1]++;
                }
            }
            pangulu_partition_symbolic_cache_finish_column(partition_cache,(int)i);
        }
        for(int_t i=0;i<n;i++){
            U_c_ptr[i+1]+=U_c_ptr[i];
        }
        for(int_t i=0;i<n;i++){
            for(int_t j=L_c_ptr[i];j<L_c_ptr[i+1];j++){
                if(L_r_idx[j]!=i){
                    U_r_idx[U_c_ptr[L_r_idx[j]]++]=i;
                }
            }
        }
        for(int_t i=n;i>0;i--){
            U_c_ptr[i]=U_c_ptr[i-1];
        }
        U_c_ptr[0]=0;

#ifdef READ_BINARY_BLOCK
        }

#endif

        *U_rowpointer=U_c_ptr;
        *U_columnindex=U_r_idx;
        // for(int_t i=0;i<n;i++){
            
        //     for(int_t j=L_c_ptr[i];j<L_c_ptr[i+1];j++){
        //         printf("%d ",L_r_idx[j]);
        //     }
        //     printf("\n");
        // }
        // for(int_t i=0;i<n;i++){
            
        //     for(int_t j=U_c_ptr[i];j<U_c_ptr[i+1];j++){
        //         printf("%d ",U_r_idx[j]);
        //     }
        //     printf("\n");
        // }
        //printf("size %d %d\n",L_c_ptr[n],U_c_ptr[n]);
}

int_32t pruneL(int_32t jcol,int_32t *U_r_idx,int_t *U_c_ptr,int_32t *L_r_idx,int_t *L_c_ptr,int_t *work_space,int_t *prune_space)
{
    if(jcol == 0)
    return 0;

    //printf("prune_space[%d]=%d\n",jcol,prune_space[jcol]);
    int_t min=U_c_ptr[jcol];
    int_t max=U_c_ptr[jcol+1];
    //printf("min=%d max=%d\n",min,max);
    int_t cmin,cmax,crow,doprune;
    doprune=0;

    for(int_t i=min;i<max;i++)
    {
        doprune=0;
        crow=U_r_idx[i];
      // printf("crow=%d i=%d max=%d\n",crow,i,max);
        cmin=L_c_ptr[crow];
        cmax=prune_space[crow];
        for(int_t j=cmin;j<cmax;j++)
        {
            if(L_r_idx[j]==jcol)
            {
                doprune=1;
                break;
            }
        }

        if(doprune==1)
        {
           // printf("crow =%d do prune!\n",crow);
            for(int_t j=cmin;j<cmax;j++)
            {
                int_32t ccrow=L_r_idx[j];
               // printf("ccrow=%d\n",ccrow);
                if(ccrow>jcol&&work_space[ccrow]==jcol)
                {
                    
                    int_32t temp=L_r_idx[cmax-1];
                    L_r_idx[cmax-1]=L_r_idx[j];
                    L_r_idx[j]=temp;
                    cmax--;
                    j--;
                }
            }
        }
        prune_space[crow]=cmax;
        //printf("min=%d max=%d i=%d\n",min,max,i);
    }
    //printf("prune_space[%d]=%d\n",jcol,prune_space[jcol]);
    return 0;
}
void fill_in_2_no_sort_pruneL(int_t n,int_t nnz,int_32t *ai, int_t *ap,int_t **L_rowpointer,int_32t **L_columnindex,int_t **U_rowpointer,int_32t **U_columnindex)
{
    int_32t relloc_zjq=nnz;
    int_32t  *U_r_idx=(int_32t*)malloc(relloc_zjq*sizeof(int_32t));//exclude diagonal
    int_t  *U_c_ptr= (int_t*)malloc((n+1)*sizeof(int_t));
    int_32t  *L_r_idx=(int_32t*)malloc(relloc_zjq*sizeof(int_32t));//include diagonal
    int_t  *L_c_ptr= (int_t*)malloc((n+1)*sizeof(int_t));
    U_c_ptr[0]=0;
    L_c_ptr[0]=0;

    int_t *parent= (int_t*)malloc((n+1)*sizeof(int_t));//for dfs
    int_t *xplore = (int_t*)malloc((n+1)*sizeof(int_t));

    int_t *work_space= (int_t*)malloc(n*sizeof(int_t)); //use this to avoid sorting
    int_t *prune_space=(int_t*)malloc(n*sizeof(int_t));

    int_t U_maxsize=relloc_zjq;
    int_t L_maxsize=relloc_zjq;

    int_t U_size=0;
    int_t L_size=0;//record quantity

    int_32t row=-1;
    int_32t oldrow=-1;
    int_t xdfs=-1;
    int_t maxdfs=-1;
    int_32t kchild=-1;
    int_32t kpar=-1;

    //int_32t num =0;

    // for(int_32t k=0;k<nnz;k++){
    //     sym_r_idx[k]=0;
    // }
    // for(int_32t k=0;k<n;k++){
    //      sym_c_ptr[k]=0;
    //      l_col_ptr[k]=0;
    // }
    // sym_c_ptr[n]=0; //this code is unnecessary

    for(int_t k=0;k<n;k++)
    {
        work_space[k]=-1;  //avoid conflict
        parent[k]=-1;
        xplore[k]=0;
    }

    //printf("into loop from 0 to n-1\n");
    for (int_t i = 0; i < n; i++)
    {
    

        int_t n_rows=ap[i+1]-ap[i];// 第i列的元素个数
        //printf("n_rows:%d\n",n_rows)
        // if(i>1294501)
        // {
        //     printf("lalalla ");
        //     printf("1111111111111 ");
        //     printf("loop is %d  ",i);
        //     printf("222222222222222 ");
        //     printf("loop is %d  n_rows is %d\n",i,n_rows);
        // }
        
    
        for(int_t k=0;k<n_rows;k++)
        {
            
            row = (ai+ap[i])[k];
            // if(i>1294501)
            // printf("row is %d\n",row);
            
            if(work_space[row]==i)
            continue;
            //printf("unvisited\n");

            work_space[row]=i;
            if(row >= i)
            {
                L_r_idx[L_size]=row;
                L_size++;

                if(L_size >= L_maxsize-100)
                {
                    //printf("plus L\n");
                    L_r_idx=(int_32t*)realloc(L_r_idx,(L_maxsize+relloc_zjq)*sizeof(int_32t));
                    L_maxsize=L_maxsize+nnz;
                }


            }
            else
            {
                U_r_idx[U_size]=row;
                U_size++;
                // if(i>1294501)
                // printf("1111111111111\n");

                if(U_size >= U_maxsize-100)
                {
                    //printf("plus U\n");
                    U_r_idx=(int_32t*)realloc(U_r_idx,(U_maxsize+relloc_zjq)*sizeof(int_32t));
                    U_maxsize=U_maxsize+nnz;
                }
                //  if(i>1294501)
                // printf("2222222222222\n");

                 //do dfs
                oldrow = -1;
                parent[row] = oldrow;
                xdfs = L_c_ptr[row];
                maxdfs = prune_space[row];//prune
                //printf("do dfs\n");
                do
                {
                    //  if(i>1294501)
                    // printf("33333333333\n");
                    /* code */
                    while(xdfs < maxdfs)
                    {
                    
                        kchild=L_r_idx[xdfs];
                        xdfs++;
                        
                        //printf("kchild=%d xdfs=%lld maxdfs=%lld i=%d work_space[kchild]=%d L_size=%lld U_size=%lld\n",kchild,xdfs,maxdfs,i,work_space[kchild],L_size,U_size);
                        if(work_space[kchild]!=i)
                        {
        
                            work_space[kchild]=i;
                            if(kchild>=i)
                            {
                                // if(i>1294501)
                                // printf("LLLLLLL\n");
                                L_r_idx[L_size]=kchild;
                                L_size++;
                                if(L_size >= L_maxsize-100)
                                {
                                    // if(i>1294501)
                                    // printf("plus L\n");
                                    L_r_idx=(int_32t*)realloc(L_r_idx,(L_maxsize+relloc_zjq)*sizeof(int_32t));
                                    L_maxsize=L_maxsize+nnz;
                                    // if(i>1294501)
                                    // printf("plus L over\n");
                                } 
                                //printf("11\n");
                            }
                            else
                            {
                                // if(i>1294501)
                                // printf("UUUUU\n");
                                U_r_idx[U_size]=kchild;
                                U_size++;
                                if(U_size >= U_maxsize-100)
                                {
                                    // if(i>1294501)
                                    // printf("plus U\n");
                                    U_r_idx=(int_32t*)realloc(U_r_idx,(U_maxsize+relloc_zjq)*sizeof(int_32t));
                                    U_maxsize=U_maxsize+nnz;
                                    // if(i>1294501)
                                    // printf("plus U over\n");
                                }

                                xplore[row]=xdfs;
                                oldrow = row;
                                row = kchild;
                                parent[row]=oldrow;
                                xdfs =  L_c_ptr[row];
                                maxdfs = prune_space[row];//prune
                               // printf("22\n");


                            }

                        }
                    }
               
                    //printf("33\n");
                    kpar = parent[row];

                    if(kpar == -1)
                    break;
                    
                    row = kpar;
                    xdfs = xplore[row];
                    maxdfs = prune_space[row];



                } while (kpar != -1);
                
            }

        }
        U_c_ptr[i+1]=U_size;
        L_c_ptr[i+1]=L_size;
        prune_space[i]=L_size;

        pruneL(i,U_r_idx,U_c_ptr,L_r_idx,L_c_ptr,work_space,prune_space); 
        

    }
    //printf("num = %d\n",num);
    //printf("Symbolic nonzero:%ld\n",L_size+U_size);
    pangulu_sort_pangulu_matrix(n,L_c_ptr,L_r_idx);
    pangulu_sort_pangulu_matrix(n,U_c_ptr,U_r_idx);

    free(parent);
    free(xplore);
    free(work_space);
    free(prune_space);
    
    *L_rowpointer=L_c_ptr;
    *L_columnindex=L_r_idx;
    *U_rowpointer=U_c_ptr;
    *U_columnindex=U_r_idx;
        
}


void pangulu_symbolic(pangulu_Smatrix *matrix,pangulu_block_Smatrix *block_Smatrix,pangulu_block_common *block_common, pangulu_common *common){
    const double symbolic_wall_start = MPI_Wtime();
    int_t **L_rowpointer=&(block_Smatrix->L_rowpointer);
    int_32t **L_columnindex=&(block_Smatrix->L_columnindex);
    int_t **U_rowpointer=&(block_Smatrix->U_rowpointer);
    int_32t **U_columnindex=&(block_Smatrix->U_columnindex);
#ifndef symmetric    
    fill_in_2_no_sort_pruneL(matrix->row,matrix->nnz,matrix->columnindex,matrix->rowpointer,L_rowpointer,L_columnindex,U_rowpointer,U_columnindex);
#else
    pangulu_partition_symbolic_cache partition_cache;
    memset(&partition_cache,0,sizeof(partition_cache));
    int_t *new_rowpointer=NULL;
    int_32t *new_columnindex=NULL;
    int_t new_nnz;
    at_plus_a_dist(matrix->row,matrix->nnz,matrix->rowpointer,matrix->columnindex,&new_nnz,&new_rowpointer,&new_columnindex);
    fill_in_sym_prune(matrix->row,new_nnz,new_columnindex,new_rowpointer,L_rowpointer,L_columnindex,U_rowpointer,U_columnindex,&partition_cache);

    int_32t N = matrix->row;
    int_t *symbolic_bptr = (int_t *)pangulu_malloc(sizeof(int_t) * (N + 1));
    int_t *Num = (int_t *)pangulu_malloc(sizeof(int_t) * N);
    int_t *U_symbolic_rowptr = (int_t *)pangulu_malloc(sizeof(int_t) * (N + 1));
    int_t *L_symbolic_rowptr = (int_t *)pangulu_malloc(sizeof(int_t) * (N + 1));

    U_symbolic_rowptr = block_Smatrix->U_rowpointer;
    L_symbolic_rowptr = block_Smatrix->L_rowpointer;
    if (pangulu_log_verbose()) printf("U_nnz = %ld\n",U_symbolic_rowptr[N]);
    if (pangulu_log_verbose()) printf("L_nnz = %ld\n",L_symbolic_rowptr[N]);
    
    int32_t *L_symbolic_colidx = NULL;
    L_symbolic_colidx = block_Smatrix->L_columnindex;
    
    int32_t *U_symbolic_colidx = NULL;
    U_symbolic_colidx = block_Smatrix->U_columnindex;
    int_t *calculate_sum = (int_t *)pangulu_malloc(sizeof(int_t) * (N + 1));
    memset(calculate_sum, 0, sizeof(int_t) * (N + 1));
    int_t *tmp_index = (int_t *)pangulu_malloc(sizeof(int_t) * (N + 5));
    for (int_t i = 0; i < N; i++) {
	    tmp_index[i] = 1;
    }
    for (int_t i = 0; i < N; i++) {
	    for (int_t j = U_symbolic_rowptr[i]; j < U_symbolic_rowptr[i + 1]; j++) {
		    tmp_index[U_symbolic_colidx[j]]++;
	    }
    }
    for (int_t i = 0; i < N; i++) {
	    calculate_sum[i + 1] = calculate_sum[i] + (tmp_index[i] * (L_symbolic_rowptr[i + 1] - L_symbolic_rowptr[i]));
    }
    if (pangulu_log_verbose()) printf("Flops: %ld \n", calculate_sum[N] * 2);
    FLOP = calculate_sum[N] * 2;
    free(tmp_index);
/*    
    int *flag = (int *)pangulu_malloc(sizeof(int) * N / 8096);
    for (int_t i = 0; i < N / 8096; i++) {
	    int gap;
	    if ((N - i * 8096) >= 8096) gap = 8096;
	    else gap = N - i * 8096;
//	    printf("N = %d, n1 = %d\n", N - i * 8096, gap);
	    flag[i] = pangulu_selectpoint(N - i * 8096, gap, L_symbolic_rowptr + i * 8096, L_symbolic_colidx);
//	    printf("flag[%d] = %d\n", i, flag[i]);
    }
    int *sum = (int *)pangulu_malloc(sizeof(int) * (N / 8096 + 1));
    sum[0] = 0;
    for (int i = 1; i < N / 8096 + 1; i++) 
    {
	    sum[i] = sum[i - 1] + flag[i - 1];
    }

    block_common->block_length = sum[N/8096]+1;

    int_t *ptr = (int_t *)pangulu_malloc(sizeof(int_t) * (block_common->block_length + 1));
    ptr[0] = 0;
    int acc = 8096;
    int cnt = 0;
    for(int i = 0;  i < N/8096; i++)
    {
	    if(flag[i] == 1)
	    {
		  cnt = cnt + 1;
		  ptr[cnt] = ptr[cnt-1] + acc;
		  acc = 8096;
	    }
	    else
	    {
		    acc += 8096;
	    }
    }
    ptr[block_common->block_length] = N;
    block_common->ptr = ptr;
*/
    /* Partition wall time includes all decision allocations, model work,
     * search, ptr[] finalization and decision-cache destruction. */
    const double partition_wall_start = MPI_Wtime();
    int block_id = 0;
    int_t *ptr = NULL;
    pangulu_partition_greedy_stats greedy_stats;
    const char *partition_mode = getenv("PANGULU_PARTITION_MODE");
    int use_greedy = !(partition_mode && (strcmp(partition_mode, "legacy") == 0 || strcmp(partition_mode, "task_view") == 0));
    int greedy_ok = use_greedy && pangulu_partition_build_greedy_v1(
        N, SLAB_SIZE, MAX_SLAB_PER_BLOCK, &partition_cache,
        L_symbolic_rowptr,L_symbolic_colidx,U_symbolic_rowptr,U_symbolic_colidx,
        &ptr, &block_id, &greedy_stats);
    if (greedy_ok)
    {
        const char *partition_algorithm = getenv("PANGULU_PARTITION_ALGORITHM");
        if (partition_algorithm == NULL || partition_algorithm[0] == 0) partition_algorithm = "greedy";
        const int partition_is_backward = strcmp(partition_algorithm, "greedy_backward") == 0 || strcmp(partition_algorithm, "greedy_backward_cached") == 0 || strcmp(partition_algorithm, "window_exact_global") == 0;
        /* Report the exact predictor selected inside the backward builder. */
        const char *backward_cost_model = greedy_stats.backward_model_id == PANGULU_PARTITION_EXACT_V4_2_ABCD
            ? (greedy_stats.backward_optimized?"v4_2_abcd_direct_log_mixed_suffix_interval_cached":"v4_2_abcd_direct_log_mixed_suffix")
            : (greedy_stats.backward_optimized?"v4_1_roofline_residual_mixed_suffix_interval_cached":"v4_1_roofline_residual_mixed_suffix");
        const char *partition_cost_model = partition_is_backward
            ? backward_cost_model
            : (strcmp(partition_algorithm, "greedy_forward_exact") == 0
               ? (pangulu_partition_model_v4_2_direct_log_enabled()?"v4_2_direct_log_base_suffix":"v4_1_exact_base_suffix")
               : (strcmp(partition_algorithm, "exhaustive_mixed_oracle") == 0
                  ? (greedy_stats.backward_model_id == PANGULU_PARTITION_EXACT_V4_2_ABCD?"v4_2_direct_log_mixed_exhaustive_oracle":"v4_1_exact_mixed_exhaustive_oracle") : "aggregate_light"));
        printf("partition greedy v1: algorithm=%s cost_model=%s P=%d max_num=%d base_blocks=%d selected_blocks=%d candidates=%ld build=%.3f ms search=%.3f ms predicted=%.6f ms\n",
               partition_algorithm, partition_cost_model, SLAB_SIZE, MAX_SLAB_PER_BLOCK, greedy_stats.base_blocks,
               greedy_stats.selected_blocks, greedy_stats.candidates,
               greedy_stats.build_seconds * 1000.0,
               greedy_stats.search_seconds * 1000.0, greedy_stats.predicted_ms);
        if (pangulu_partition_verbose()) printf("partition hierarchy timing: mode=observe summary_build=%.3f ms base_predict=%.3f ms build_control=%.3f ms cheap_feature=%.3f ms cheap_predict=%.3f ms candidate_summary=%.3f ms exact_predict=%.3f ms gate=%.3f ms search_control=%.3f ms decision_internal=%.3f ms\n",
               greedy_stats.summary_build_seconds * 1000.0,
               greedy_stats.base_predict_seconds * 1000.0,
               (greedy_stats.build_seconds - greedy_stats.summary_build_seconds - greedy_stats.base_predict_seconds) * 1000.0,
               greedy_stats.cheap_feature_seconds * 1000.0,
               greedy_stats.cheap_predict_seconds * 1000.0,
               greedy_stats.candidate_summary_seconds * 1000.0,
               greedy_stats.exact_predict_seconds * 1000.0,
               greedy_stats.gate_seconds * 1000.0,
               greedy_stats.search_control_seconds * 1000.0,
               (greedy_stats.build_seconds + greedy_stats.search_seconds) * 1000.0);
        if (strcmp(partition_algorithm, "greedy_gated") == 0)
        {
            printf("partition gated coarse filter: topk=%d epsilon_points=%.3f anchor_width=2 steps=%ld coarse_candidates=%ld exact_candidates=%ld retention=%.3f%% avg_exact_candidates=%.3f\n",
                   greedy_stats.gate_topk, 100.0 * greedy_stats.gate_epsilon,
                   greedy_stats.gate_steps, greedy_stats.coarse_candidates,
                   greedy_stats.coarse_survivors,
                   greedy_stats.coarse_candidates > 0 ? 100.0 * greedy_stats.coarse_survivors / greedy_stats.coarse_candidates : 0.0,
                   greedy_stats.gate_steps > 0 ? (double)greedy_stats.coarse_survivors / greedy_stats.gate_steps : 0.0);
        }
        else if (strcmp(partition_algorithm, "greedy_enum") == 0)
        {
        printf("partition coarse gate: mode=offline_oracle source=base_prefix topk=%d epsilon_points=%.3f steps=%ld candidates=%ld survivors=%ld retention=%.3f%% avg_candidates=%.3f avg_survivors=%.3f\n",
               greedy_stats.gate_topk, 100.0 * greedy_stats.gate_epsilon,
               greedy_stats.gate_steps, greedy_stats.coarse_candidates,
               greedy_stats.coarse_survivors,
               greedy_stats.coarse_candidates > 0 ? 100.0 * greedy_stats.coarse_survivors / greedy_stats.coarse_candidates : 0.0,
               greedy_stats.gate_steps > 0 ? (double)greedy_stats.coarse_candidates / greedy_stats.gate_steps : 0.0,
               greedy_stats.gate_steps > 0 ? (double)greedy_stats.coarse_survivors / greedy_stats.gate_steps : 0.0);
        printf("partition coarse ranking: top1_hits=%ld top1_coverage=%.3f%% top1_regret_avg=%.3f points top1_regret_max=%.3f points top2_hits=%ld top2_coverage=%.3f%% top2_regret_avg=%.3f points top2_regret_max=%.3f points top4_hits=%ld top4_coverage=%.3f%% top4_regret_avg=%.3f points top4_regret_max=%.3f points\n",
               greedy_stats.coarse_top1_hits,
               greedy_stats.gate_steps > 0 ? 100.0 * greedy_stats.coarse_top1_hits / greedy_stats.gate_steps : 0.0,
               greedy_stats.gate_steps > 0 ? 100.0 * greedy_stats.coarse_top1_regret_sum / greedy_stats.gate_steps : 0.0,
               100.0 * greedy_stats.coarse_top1_regret_max,
               greedy_stats.coarse_top2_hits,
               greedy_stats.gate_steps > 0 ? 100.0 * greedy_stats.coarse_top2_hits / greedy_stats.gate_steps : 0.0,
               greedy_stats.gate_steps > 0 ? 100.0 * greedy_stats.coarse_top2_regret_sum / greedy_stats.gate_steps : 0.0,
               100.0 * greedy_stats.coarse_top2_regret_max,
               greedy_stats.coarse_top4_hits,
               greedy_stats.gate_steps > 0 ? 100.0 * greedy_stats.coarse_top4_hits / greedy_stats.gate_steps : 0.0,
               greedy_stats.gate_steps > 0 ? 100.0 * greedy_stats.coarse_top4_regret_sum / greedy_stats.gate_steps : 0.0,
               100.0 * greedy_stats.coarse_top4_regret_max);
        }
        else if (strcmp(partition_algorithm, "greedy") == 0)
        {
            printf("partition binary gate: low=%.3f%% high=%.3f%% exact_threshold=%.3f%% boundaries=%ld direct_merge=%ld direct_cut=%ld refine_calls=%ld refine_rate=%.3f%% refine_merge=%ld refine_cut=%ld v4_success=%ld v4_fallback=%ld hard_cap=%ld\n",
                   100.0 * greedy_stats.binary_low_ratio, 100.0 * greedy_stats.binary_high_ratio,
                   100.0 * PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO,
                   greedy_stats.binary_boundaries, greedy_stats.binary_direct_merge,
                   greedy_stats.binary_direct_cut, greedy_stats.binary_refine_calls,
                   greedy_stats.binary_boundaries > 0 ? 100.0 * greedy_stats.binary_refine_calls / greedy_stats.binary_boundaries : 0.0,
                   greedy_stats.binary_refine_merge, greedy_stats.binary_refine_cut,
                   greedy_stats.v4_refine_success, greedy_stats.v4_refine_fallback,
                   greedy_stats.binary_hard_cap);
        }
        else if (partition_is_backward)
        {
            printf("partition backward model: name=%s selection=%s\n",pangulu_partition_exact_model_name((enum pangulu_partition_exact_model)greedy_stats.backward_model_id),
                   greedy_stats.backward_model_explicit?"explicit":"default_legacy");
            printf("partition backward exact: direction=right_to_left threshold=%.3f%% boundaries=%ld merges=%ld keeps=%ld hard_cap=%ld v4_success=%ld suffix_cost_cache=enabled interval_cache=%s hits=%ld misses=%ld build=%.3f_ms cache_threads=%d task_threads=%d\n",
                   100.0 * PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO,
                   greedy_stats.binary_boundaries, greedy_stats.binary_refine_merge,
                   greedy_stats.binary_refine_cut, greedy_stats.binary_hard_cap,
                   greedy_stats.v4_refine_success,
                   greedy_stats.backward_optimized?"enabled":"disabled",
                   greedy_stats.interval_cache_hits,greedy_stats.interval_cache_misses,
                   greedy_stats.interval_cache_build_seconds*1000.0,
                   pangulu_partition_cache_threads(8),pangulu_partition_task_threads(64));
        }
        else if (strcmp(partition_algorithm, "greedy_forward_exact") == 0)
        {
            printf("partition forward exact: direction=left_to_right threshold=%.3f%% boundaries=%ld merges=%ld keeps=%ld hard_cap=%ld v4_success=%ld light_gate=disabled\n",
                   100.0 * PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO,
                   greedy_stats.binary_boundaries, greedy_stats.binary_refine_merge,
                   greedy_stats.binary_refine_cut, greedy_stats.binary_hard_cap,
                   greedy_stats.v4_refine_success);
        }
        if (strcmp(partition_algorithm, "uniform_nb") == 0)
        {
            printf("partition uniform NB: selected_NB=%d width=%d max_trained_NB=%d baseline=%.6f ms best=%.6f ms benefit=%.3f%% threshold=%.3f%%\n",
                   greedy_stats.selected_nb, greedy_stats.selected_uniform_width, greedy_stats.uniform_max_nb,
                   greedy_stats.uniform_baseline_ms, greedy_stats.uniform_best_ms,
                   100.0 * greedy_stats.uniform_benefit_ratio,
                   100.0 * PANGULU_PARTITION_GREEDY_MIN_BENEFIT_RATIO);
        }
    }
    else
    {
    printf("partition task model: mode=%s hardware=%s P=%d max_num=%d\n",
           pangulu_partition_model_v4_2_direct_log_enabled()?"v4_2_direct_log":(pangulu_partition_model_v4_1_enabled()?"v4_1_exact":"light"),
           pangulu_partition_model_v4_2_direct_log_enabled()?PANGULU_PARTITION_XGBOOST_V4_2_DIRECT_LOG_HARDWARE_ID:(pangulu_partition_model_v4_1_enabled()?PANGULU_PARTITION_XGBOOST_V4_1_HARDWARE_ID:"legacy"),
           SLAB_SIZE,MAX_SLAB_PER_BLOCK);
    int acc_rows = 0;
    int acc_slabs = 0;
    int max_blocks = (N + SLAB_SIZE - 1) / SLAB_SIZE + 1;
    ptr = (int_t *)pangulu_malloc(sizeof(int_t) * (max_blocks + 1));

    ptr[0] = 0;
    double partition_decision_seconds = 0.0;
    double partition_decision_max_seconds = 0.0;
    int_t partition_decision_calls = 0;
    int_t partition_model_cuts = 0, partition_hard_cap_cuts = 0, partition_effective_cuts = 0;
//    for (int_t i = 0; i < (N - N%SLAB_SIZE) / SLAB_SIZE; ++i)
    /*
     * This loop deliberately remains serial. block_id, acc_rows and
     * acc_slabs form a prefix state, and ptr[] is emitted from that state.
     * Parallelizing it races all four objects and produces nondeterministic
     * or unordered block boundaries.
     */
    for (int_t i = 0; i < N / SLAB_SIZE; ++i)
    {
        int  rows_left  = N - i * SLAB_SIZE;
        int  this_slab  = (rows_left >= SLAB_SIZE) ? SLAB_SIZE : rows_left;
//        int  this_slab  = N/2;

        struct timeval partition_decision_start;
        pangulu_time_check_begin(&partition_decision_start);
        int want_cut = pangulu_selectpoint(N, i * SLAB_SIZE, this_slab, L_symbolic_rowptr, L_symbolic_colidx, U_symbolic_rowptr, U_symbolic_colidx);
        int model_cut = want_cut;
        want_cut = pangulu_partition_apply_override((int)(i * SLAB_SIZE), want_cut);
        int override_active = pangulu_partition_override_active((int)(i * SLAB_SIZE));
        int hard_cap = (acc_slabs >= MAX_SLAB_PER_BLOCK - 1);
        int effective_cut = override_active ? want_cut : (want_cut || hard_cap);
        partition_model_cuts += model_cut != 0;
        partition_hard_cap_cuts += (!override_active && !model_cut && hard_cap);
        partition_effective_cuts += effective_cut != 0;
        double partition_decision_elapsed = pangulu_time_check_end(&partition_decision_start);
        partition_decision_seconds += partition_decision_elapsed;
        if (partition_decision_elapsed > partition_decision_max_seconds) partition_decision_max_seconds = partition_decision_elapsed;
        partition_decision_calls++;
        if (pangulu_partition_verbose()) {
            printf("partition candidate [%ld/%ld]: origin=%d rows=%d elapsed=%.3f ms model_cut=%d hard_cap=%d effective_cut=%d\n",
               (long)partition_decision_calls, (long)(N / SLAB_SIZE), (int)(i * SLAB_SIZE), this_slab,
               partition_decision_elapsed * 1000.0, model_cut, hard_cap, effective_cut);
            fflush(stdout);
        }
        if (effective_cut)
        {
            block_id++;
            ptr[block_id] = ptr[block_id - 1] + acc_rows + this_slab;
//          printf("ptr[%d] = %d\n",block_id,ptr[block_id]);
            acc_rows      = 0;
            acc_slabs     = 0;
        }
        else
        {
            acc_rows += this_slab;
            acc_slabs++;
        }
    }

    printf("partition decision overhead: total %.6f s, calls=%ld, avg=%.3f ms, max=%.3f ms\n",
           partition_decision_seconds, (long)partition_decision_calls,
           partition_decision_calls > 0 ? partition_decision_seconds * 1000.0 / partition_decision_calls : 0.0,
           partition_decision_max_seconds * 1000.0);
    pangulu_partition_report_decisions();
    pangulu_partition_report_stages();
    ppv_workspace_release();
    pangulu_partition_suffix_cache_reset();
    printf("partition boundary distribution: model_cuts=%ld hard_cap_only_cuts=%ld effective_cuts=%ld effective_no_cuts=%ld\n", (long)partition_model_cuts, (long)partition_hard_cap_cuts, (long)partition_effective_cuts, (long)(partition_decision_calls - partition_effective_cuts));

//    if (acc_rows > 0 || block_id == 0)
//    {
//        block_id++;
//        ptr[block_id] = N -(N%SLAB_SIZE);
//        ptr[block_id] = N;
//    }
  
//    block_id++;
//    ptr[block_id] = N/2;
    /*
     * Append only a nonempty tail. The last full slab may already have
     * emitted N; appending N again would create a zero-size block [N, N).
     */
    if (ptr[block_id] < N)
    {
        block_id++;
        ptr[block_id] = N;
    }
    } /* legacy/fallback partitioner */
    pangulu_partition_symbolic_cache_destroy(&partition_cache);

//    printf("block_id = %d\n",block_id);
    ptr = (int_t *)realloc(ptr,sizeof(int_t)*(block_id+1));
    block_common->block_length = block_id;
    block_common->ptr = ptr;
    if (common->cut_num >= 0 && common->cut_pos != NULL)
    {
        int manual_ok = 1;
        int manual_len = common->cut_num + 2;
        if (common->cut_pos[0] != 0 || common->cut_pos[manual_len - 1] != N) manual_ok = 0;
        for (int q = 1; manual_ok && q < manual_len; q++)
            if (common->cut_pos[q] <= common->cut_pos[q - 1] || common->cut_pos[q] > N) manual_ok = 0;
        if (!manual_ok)
        {
            fprintf(stderr, "invalid manual partition ptr: expected monotonic ptr[0]=0 ptr[end]=%ld\n", (long)N);
            MPI_Abort(MPI_COMM_WORLD, 3);
        }
        int_t *manual_ptr = (int_t *)pangulu_malloc(sizeof(int_t) * manual_len);
        for (int q = 0; q < manual_len; q++) manual_ptr[q] = common->cut_pos[q];
        free(block_common->ptr);
        block_common->block_length = manual_len - 1;
        block_common->ptr = manual_ptr;
        ptr = manual_ptr;
        block_id = manual_len - 1;
        printf("partition manual ptr override: cuts=%d block_length=%d\n", common->cut_num, block_common->block_length);
    }
    const char *partition_ptr_audit_path = getenv("PANGULU_PARTITION_PTR_AUDIT");
    if (partition_ptr_audit_path != NULL && partition_ptr_audit_path[0] != '\0')
    {
        FILE *partition_ptr_audit_fp = fopen(partition_ptr_audit_path, "w");
        if (partition_ptr_audit_fp != NULL)
        {
            fprintf(partition_ptr_audit_fp, "block_index,ptr\n");
            for (int q = 0; q <= block_common->block_length; q++)
                fprintf(partition_ptr_audit_fp, "%d,%ld\n", q, (long)block_common->ptr[q]);
            fclose(partition_ptr_audit_fp);
        }
        else
        {
            fprintf(stderr, "warning: failed to open PANGULU_PARTITION_PTR_AUDIT=%s\n", partition_ptr_audit_path);
        }
    }
    const double partition_wall_ms = (MPI_Wtime() - partition_wall_start) * 1000.0;
    printf("wall_clock partition_decision_total_ms=%.3f\n", partition_wall_ms);

//    block_common->block_length = common->cut_num + 1;
//    block_common->ptr = common->cut_pos;
//============write coo=====================================
/*
    char file_name[512];
    sprintf(file_name,"%s.csv","para-8_after_symbolic");
    FILE *fp = fopen(file_name,"a");
    for(int i = 0; i < N; i++)
    {
	    for(int j = L_symbolic_rowptr[i]; j <  L_symbolic_rowptr[i+1]; j++)
	    {
		    fprintf(fp,"%d,%d,1\n",i,L_symbolic_colidx[j]);
	    }
    }
    for(int i = 0; i < N; i++)
    {
	    for(int j = U_symbolic_rowptr[i]; j <  U_symbolic_rowptr[i+1]; j++)
	    {
		    fprintf(fp,"%d,%d,1\n",i,U_symbolic_colidx[j]);
	    }
    }
    fclose(fp);
*/
//==========================================================
    free(symbolic_bptr);
    free(Num);
    free(new_rowpointer);
    free(new_columnindex);
    const double symbolic_wall_ms = (MPI_Wtime() - symbolic_wall_start) * 1000.0;
    printf("wall_clock symbolic_total_ms=%.3f\n", symbolic_wall_ms);
//    printf("L_nnz = %d\n",block_Smatrix->L_rowpointer[N]);
/*    free(U_symbolic_rowptr);
    free(L_symbolic_rowptr);
    free(calculate_sum);
    free(tmp_index);*/

#endif
}

#endif
