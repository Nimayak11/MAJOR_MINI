FROM continuumio/miniconda3

WORKDIR /app


RUN conda create -y -n mfa_env python=3.11


RUN /bin/bash -c "source activate mfa_env && \
    conda install -y -c conda-forge montreal-forced-aligner && \
    mfa --help"


ENV PATH /opt/conda/envs/mfa_env/bin:$PATH


RUN mkdir -p /root/Documents/MFA/pretrained_models


RUN mfa model download acoustic english_mfa

CMD ["/bin/bash"]
