#include "stm32f4xx.h"

void delay(volatile uint32_t count)
{
    while (count--)
    {
        __asm volatile ("nop");
    }
}

int main(void)
{
    /* Enable GPIOC clock */
    RCC->AHB1ENR |= RCC_AHB1ENR_GPIOCEN;

    /* PC13 as output */
    GPIOC->MODER &= ~(3U << (13 * 2));
    GPIOC->MODER |=  (1U << (13 * 2));

    while (1)
    {
        /* Toggle PC13 */
        GPIOC->ODR ^= (1U << 13);

        delay(1000000);
    }
}