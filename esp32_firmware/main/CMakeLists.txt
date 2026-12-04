idf_component_register(SRCS "main.cpp" "model_data.cc"
                       INCLUDE_DIRS "."
                       REQUIRES driver freertos esp_log)
