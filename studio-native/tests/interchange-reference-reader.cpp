// Optional native QA against syoyo/safetensors-cpp (not an app dependency).
#include <filesystem>
#include <iostream>
#define SAFETENSORS_CPP_IMPLEMENTATION
#include "safetensors.hh"
int main(int argc,char**argv){
    if(argc!=3||std::filesystem::exists(argv[2]))return 2;
    safetensors::safetensors_t file;std::string warning,error;
    if(!safetensors::load_from_file(argv[1],&file,&warning,&error)||!safetensors::validate_data_offsets(file,error)){std::cerr<<error;return 1;}
    if(file.tensors.size()!=3||file.metadata.size()<3)return 3;
    for(size_t i=0;i<file.tensors.size();++i){
        safetensors::tensor_t t;if(!file.tensors.at(i,&t)||t.dtype!=safetensors::kBFLOAT16||t.shape.size()!=2)return 4;
        std::cout<<file.tensors.keys()[i]<<" "<<t.shape[0]<<"x"<<t.shape[1]<<" "<<t.data_offsets[0]<<":"<<t.data_offsets[1]<<"\n";
    }
    if(!safetensors::save_to_file(file,argv[2],&warning,&error)){std::cerr<<error;return 1;}return 0;
}
